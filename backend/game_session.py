"""GameSession — runs the chess detection loop in a background thread.

The WebSocket server creates one GameSession per client and drives it
via thread-safe command methods.  The session continuously renders
frames (JPEG → base64) and exposes them via get_latest().
"""

from __future__ import annotations

import base64
import json as _json
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import chess
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chess_vision.board.auto_corners import auto_detect_corners, XCornerDetector
from chess_vision.inference.yolo_detect import (
    YoloPieceDetector,
    compute_square_centers,
    compute_crop_region,
    compute_board_quad,
)
from chess_vision.game.move_scorer import (
    MoveDetectorV2,
    get_move_data,
    calculate_score,
    should_undo,
)
from chess_vision.game.pgn import generate_pgn, save_pgn
from chess_ai.engine.stockfish_engine import StockfishEngine, EngineResult
from chess_ai.visualization.overlay import draw_move_overlay, draw_board_overlay
from chess_ai.detection.board_state import infer_board_from_state, is_starting_position

MODEL_PATH    = ROOT / "models" / "chesscam_pieces.onnx"
XCORNERS_PATH = ROOT / "models" / "chesscam_xcorners.onnx"
CORNERS_FILE  = ROOT / "corners.json"
GAMES_DIR     = ROOT / "games"

# Reduce camera/detector warmup latency on Windows.
# 40 frames at 20 FPS is ~2 seconds of startup delay.
WARMUP_FRAMES        = 10
HINT_DURATION        = 12.0


def list_available_cameras(max_index: int = 10) -> list[int]:
    """Return a list of camera indices that can be opened successfully."""
    import platform as _platform

    backends: list[int] = []
    if _platform.system() == "Windows":
        if hasattr(cv2, "CAP_DSHOW"):
            backends.append(cv2.CAP_DSHOW)
        if hasattr(cv2, "CAP_MSMF"):
            backends.append(cv2.CAP_MSMF)
    backends.append(cv2.CAP_ANY)

    available: list[int] = []
    for index in range(max_index + 1):
        for backend in backends:
            try:
                cap = cv2.VideoCapture(index, backend)
            except Exception:
                continue
            if not cap.isOpened():
                try:
                    cap.release()
                except Exception:
                    pass
                continue

            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FPS, 25)
            good = False
            for _ in range(2):
                ret, _ = cap.read()
                if ret:
                    good = True
                    break
            try:
                cap.release()
            except Exception:
                pass
            if good:
                available.append(index)
                break
    return available


UNDO_CHECK_DELAY     = 0.5
UNDO_MAX_WINDOW      = 3.0
HAND_TRIGGER_DELAY   = 0.15
HAND_RATIO_THRESHOLD = 0.5
JPEG_QUALITY         = 75
LOOP_INTERVAL        = 0.03   # 33 FPS target


class GameSession:
    """One session per WebSocket client."""

    LOADING    = "loading"
    CONFIRMING = "confirming"
    PLAYING    = "playing"
    GAME_OVER  = "game_over"
    ERROR      = "error"

    def __init__(
        self,
        camera: int = int(__import__('os').environ.get('CAMERA_INDEX', '0')),
        engine_path: Optional[str] = None,
        engine_depth: int = 15,
        engine_time: float = 0.5,
        ema: float = 0.4,
        greedy_delay: float = 0.5,
    ):
        self._cam_idx      = camera
        self._engine_path  = engine_path or self._find_engine()
        self._engine_depth = engine_depth
        self._engine_time  = engine_time
        self._ema          = ema
        self._greedy_delay = greedy_delay

        self._lock  = threading.Lock()
        self._latest: Optional[dict] = None

        # game state
        self._phase          = self.LOADING
        self._player_side    = chess.WHITE
        self._side_set       = threading.Event()
        self._board          = chess.Board()
        self._san_history:   list[str]         = []
        self._move_history:  list[chess.Move]  = []
        self._move_data_hist: list             = []
        self._hint:          Optional[EngineResult] = None
        self._hint_expiry    = 0.0
        self._hint_speak     = False
        self._greedy_pending = False
        self._last_fire_time = 0.0
        self._hand_low_start: Optional[float]  = None
        self._loading_progress = 0.0
        self._confirm_turn   = chess.WHITE

        # command flags (set from WS thread, consumed in loop thread)
        self._cmd_hint    = False
        self._cmd_reset   = False
        self._cmd_clear   = False
        self._cmd_confirm = False
        self._cmd_fresh   = False
        self._cmd_recal   = False

        self._thread:  Optional[threading.Thread] = None
        self._running  = False

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)

    def get_latest(self) -> Optional[dict]:
        with self._lock:
            return self._latest

    # ── commands (called from WebSocket coroutine) ────────────────────────────

    def set_side(self, side: str):
        with self._lock:
            self._player_side = chess.WHITE if side == "white" else chess.BLACK
        self._side_set.set()

    def cmd_hint(self):
        with self._lock:
            self._cmd_hint = True

    def cmd_reset(self):
        with self._lock:
            self._cmd_reset = True

    def cmd_clear_hint(self):
        with self._lock:
            self._cmd_clear = True

    def cmd_confirm(self, turn: str):
        with self._lock:
            self._confirm_turn = chess.WHITE if turn == "white" else chess.BLACK
            self._cmd_confirm  = True

    def cmd_fresh_start(self):
        with self._lock:
            self._cmd_fresh = True

    def cmd_recalibrate(self):
        with self._lock:
            self._cmd_recal = True

    # ── background loop ───────────────────────────────────────────────────────

    def _run(self):
        import os as _os
        import platform as _platform

        def _try_open_camera(index: int):
            backends = []
            if _platform.system() == "Windows":
                if hasattr(cv2, "CAP_DSHOW"): backends.append(cv2.CAP_DSHOW)
                if hasattr(cv2, "CAP_MSMF"): backends.append(cv2.CAP_MSMF)
            backends.append(cv2.CAP_ANY)

            indices = [index] + [i for i in range(0, 5) if i != index]
            for backend in backends:
                for try_idx in indices:
                    try:
                        cap = cv2.VideoCapture(try_idx, backend)
                    except Exception:
                        continue
                    if not cap.isOpened():
                        try:
                            cap.release()
                        except Exception:
                            pass
                        continue

                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    cap.set(cv2.CAP_PROP_FPS, 25)
                    good = False
                    for _ in range(3):
                        ret, _ = cap.read()
                        if ret:
                            good = True
                            break
                    if good:
                        print(f"→ Opened USB camera index {try_idx} with backend {backend}",
                              file=sys.stderr, flush=True)
                        return cap
                    try:
                        cap.release()
                    except Exception:
                        pass
                # continue to next backend
            return None

        # 1. Try direct USB camera index
        cap = _try_open_camera(self._cam_idx)
        if cap is None or not cap.isOpened():
            # 2. Fall back to camera bridge (Docker-on-Windows or remote MJPEG)
            bridge_url = _os.environ.get("CAMERA_BRIDGE_URL", "").strip()
            if bridge_url:
                print(f"Direct camera failed. Trying bridge: {bridge_url}", file=_sys.stderr, flush=True)
                backend = cv2.CAP_FFMPEG if hasattr(cv2, 'CAP_FFMPEG') else cv2.CAP_ANY
                cap = cv2.VideoCapture(bridge_url, backend)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    cap.set(cv2.CAP_PROP_FPS, 25)
                    for _ in range(5):
                        cap.read()
                    print("✓ Using camera bridge", file=_sys.stderr, flush=True)
            if cap is None or not cap.isOpened():
                self._publish_error("Camera not available")
                return
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, 25)
        for _ in range(5):
            cap.read()

        # model
        if not MODEL_PATH.exists():
            self._publish_error(f"Model not found: {MODEL_PATH}"); return
        detector = YoloPieceDetector(str(MODEL_PATH), ema_decay=self._ema)
        xcorner  = XCornerDetector(str(XCORNERS_PATH)) if XCORNERS_PATH.exists() else None

        # engine (optional)
        engine: Optional[StockfishEngine] = None
        if self._engine_path:
            try:
                engine = StockfishEngine(self._engine_path, depth=self._engine_depth,
                                         think_time=self._engine_time)
                engine.start()
            except Exception as e:
                print(f"Engine failed: {e}")

        # corners
        ret, frame = cap.read()
        if not ret:
            self._publish_error("Failed to read first frame"); return
        corners     = self._load_corners(frame, xcorner, detector)
        sq_centers  = compute_square_centers(corners, frame.shape)
        crop_region = compute_crop_region(corners)
        board_quad  = compute_board_quad(corners)

        # ── PHASE: LOADING (warmup) ───────────────────────────────────────────
        with self._lock: self._phase = self.LOADING

        for i in range(WARMUP_FRAMES):
            if not self._running: break
            ret, f = self._fresh(cap)
            if ret:
                dets   = detector.detect_raw(f, crop_region=crop_region)
                update = detector.detections_to_board(dets, sq_centers, board_quad)
                detector.update_state(update)
                disp   = f.copy()
                draw_board_overlay(disp, corners, dets, board_quad)
                prog = (i + 1) / WARMUP_FRAMES
                self._publish(disp, self._state(
                    self.LOADING, chess.Board(),
                    loading_progress=prog,
                    detected_pieces=int(np.sum(np.max(detector.state, axis=1) > 0.3)),
                ))
            time.sleep(LOOP_INTERVAL)

        # ── PHASE: CONFIRMING ─────────────────────────────────────────────────
        with self._lock: self._phase = self.CONFIRMING
        board = chess.Board()

        while self._running:
            with self._lock:
                do_confirm = self._cmd_confirm; self._cmd_confirm = False
                do_fresh   = self._cmd_fresh;   self._cmd_fresh   = False
                do_recal   = self._cmd_recal;   self._cmd_recal   = False
                c_turn     = self._confirm_turn
                ps         = self._player_side

            if do_fresh:
                board = chess.Board()
                with self._lock: self._phase = self.PLAYING
                break

            if do_confirm:
                candidate = infer_board_from_state(detector.state, turn=c_turn)
                board = candidate if candidate else chess.Board()
                board.turn = c_turn
                with self._lock: self._phase = self.PLAYING
                break

            if do_recal:
                corners, sq_centers, crop_region, board_quad = \
                    self._recal(cap, detector, xcorner, corners)

            ret, frame = self._fresh(cap)
            if not ret: time.sleep(LOOP_INTERVAL); continue

            dets   = detector.detect_raw(frame, crop_region=crop_region)
            update = detector.detections_to_board(dets, sq_centers, board_quad)
            detector.update_state(update)

            n = int(np.sum(np.max(detector.state, axis=1) > 0.3))
            candidate = infer_board_from_state(detector.state, turn=c_turn)
            label     = "Starting position" if (candidate and is_starting_position(candidate)) \
                        else f"Mid-game detected  ({n} pieces)"

            disp = frame.copy()
            draw_board_overlay(disp, corners, dets, board_quad)
            self._publish(disp, self._state(
                self.CONFIRMING, candidate or chess.Board(),
                position_label=label, detected_pieces=n,
            ))
            time.sleep(LOOP_INTERVAL)

        # ── PHASE: PLAYING ────────────────────────────────────────────────────
        with self._lock:
            self._board = board
            self._san_history.clear()
            self._move_history.clear()
            self._move_data_hist.clear()
            self._greedy_pending = False
            self._hint = None
            self._hint_expiry = 0.0

        move_det = MoveDetectorV2(greedy_delay=self._greedy_delay)

        while self._running:
            t0 = time.monotonic()

            # consume commands
            with self._lock:
                do_hint   = self._cmd_hint;  self._cmd_hint  = False
                do_reset  = self._cmd_reset; self._cmd_reset = False
                do_clear  = self._cmd_clear; self._cmd_clear = False
                do_fresh  = self._cmd_fresh; self._cmd_fresh = False
                do_recal  = self._cmd_recal; self._cmd_recal = False
                ps        = self._player_side
                bd        = self._board

            if do_reset or do_fresh:
                bd = chess.Board()
                with self._lock:
                    self._board = bd
                    self._san_history.clear(); self._move_history.clear()
                    self._move_data_hist.clear()
                    self._greedy_pending = False; self._last_fire_time = 0.0
                    self._hint = None;            self._hint_expiry    = 0.0
                detector.state[:] = 0; detector.initialized = False
                move_det = MoveDetectorV2(greedy_delay=self._greedy_delay)

            if do_clear:
                with self._lock: self._hint = None; self._hint_expiry = 0.0

            if do_recal:
                corners, sq_centers, crop_region, board_quad = \
                    self._recal(cap, detector, xcorner, corners)

            if do_hint and engine and not bd.is_game_over() and bd.turn == ps:
                result = engine.get_best_move(bd)
                if result:
                    with self._lock:
                        self._hint = result
                        self._hint_expiry = time.time() + HINT_DURATION
                        self._hint_speak  = True

            # detection
            ret, frame = self._fresh(cap)
            if not ret:
                time.sleep(LOOP_INTERVAL); continue

            dets   = detector.detect_raw(frame, crop_region=crop_region)
            update = detector.detections_to_board(dets, sq_centers, board_quad)

            expected = len([s for s in chess.SQUARES if bd.piece_at(s)])
            detected = int(np.sum(np.max(update, axis=1) > 0.3))
            now      = time.monotonic()

            if detected < expected * HAND_RATIO_THRESHOLD:
                self._hand_low_start = self._hand_low_start or now
                hand = (now - self._hand_low_start) >= HAND_TRIGGER_DELAY
            else:
                self._hand_low_start = None
                hand = False

            if not hand:
                detector.update_state(update)

            # render
            disp = frame.copy()
            draw_board_overlay(disp, corners, dets, board_quad)

            with self._lock:
                h_active = self._hint is not None and time.time() < self._hint_expiry
                h_local  = self._hint
                do_speak = self._hint_speak
                self._hint_speak = False

            if h_active and h_local:
                draw_move_overlay(disp, corners, h_local.move)

            over_text = self._over_text(bd) if bd.is_game_over() else None
            if over_text:
                with self._lock: self._phase = self.GAME_OVER

            h_data = None
            if h_active and h_local:
                h_data = {
                    "san":        h_local.san,
                    "text":       h_local.human_text,
                    "eval":       h_local.eval_label,
                    "confidence": round(h_local.confidence_pct, 1),
                }

            with self._lock:
                san_hist = list(self._san_history)

            self._publish(disp, {
                "phase":            self._phase,
                "player_side":      "white" if ps == chess.WHITE else "black",
                "fen":              bd.fen(),
                "turn":             "white" if bd.turn == chess.WHITE else "black",
                "is_player_turn":   bd.turn == ps,
                "move_count":       bd.fullmove_number,
                "san_history":      san_hist,
                "hint":             h_data,
                "hint_speak":       do_speak,
                "hand_on_board":    hand,
                "game_over_text":   over_text,
                "position_label":   "Starting position" if is_starting_position(bd)
                                    else f"Move {bd.fullmove_number}",
                "loading_progress": 1.0,
                "detected_pieces":  detected,
                "check":            bd.is_check() and not bd.is_game_over(),
            })

            if bd.is_game_over() or hand:
                time.sleep(max(0, LOOP_INTERVAL - (time.monotonic() - t0))); continue

            # auto-undo
            with self._lock:
                gp = self._greedy_pending
                lf = self._last_fire_time
                mh = list(self._move_data_hist)

            if gp and mh and (now - lf) >= UNDO_CHECK_DELAY:
                last = mh[-1]
                if should_undo(detector.state, last):
                    rs = float("-inf"); rd = None; sec = float("-inf")
                    for m2 in bd.legal_moves:
                        d2 = get_move_data(bd, m2); s2 = calculate_score(detector.state, d2)
                        if s2 > rs: sec = rs; rs = s2; rd = d2
                        elif s2 > sec: sec = s2
                    if rd and rs >= MoveDetectorV2.MIN_SCORE and rs - sec >= MoveDetectorV2.SCORE_MARGIN:
                        bd.push(bd.parse_san(rd.san))
                        with self._lock:
                            self._board = bd
                            self._move_history.append(bd.peek())
                            self._san_history.append(rd.san)
                            self._move_data_hist.append(rd)
                            self._last_fire_time = time.monotonic()
                            self._hint = None; self._hint_expiry = 0.0
                    else:
                        bd.pop()
                        with self._lock:
                            self._board = bd
                            if self._move_history:   self._move_history.pop()
                            if self._san_history:    self._san_history.pop()
                            if self._move_data_hist: self._move_data_hist.pop()
                            self._greedy_pending = False
                        move_det.mark_undone(last.san)
                elif (now - lf) >= UNDO_MAX_WINDOW:
                    with self._lock: self._greedy_pending = False

            # move detection
            with self._lock: bd_snap = self._board
            san = move_det.detect_move(bd_snap, detector.state)
            if san:
                try:
                    mv    = bd_snap.parse_san(san)
                    mdata = get_move_data(bd_snap, mv)
                    bd_snap.push(mv)
                    with self._lock:
                        self._board = bd_snap
                        self._move_history.append(mv)
                        self._san_history.append(san)
                        self._move_data_hist.append(mdata)
                        self._last_fire_time = time.monotonic()
                        self._greedy_pending = True
                        self._hint = None; self._hint_expiry = 0.0
                except Exception:
                    pass

            time.sleep(max(0, LOOP_INTERVAL - (time.monotonic() - t0)))

        if engine: engine.stop()
        cap.release()

        # save PGN
        with self._lock:
            mh = list(self._move_history)
            bd_final = self._board
        if mh:
            GAMES_DIR.mkdir(exist_ok=True)
            from datetime import datetime
            ts  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
            res = ("0-1" if bd_final.turn == chess.WHITE else "1-0") \
                  if bd_final.is_checkmate() else ("1/2-1/2" if bd_final.is_game_over() else "*")
            pgn = generate_pgn(mh, white_name="Player", black_name="Opponent", result=res)
            save_pgn(pgn, GAMES_DIR / f"{ts}_web_ai.pgn")

    # ── helpers ───────────────────────────────────────────────────────────────

    def _publish(self, frame: np.ndarray, state: dict):
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        b64    = base64.b64encode(buf).decode("ascii")
        with self._lock:
            self._latest = {"image": b64, "state": state}

    def _publish_error(self, msg: str):
        with self._lock:
            self._latest = {"image": "", "state": {"phase": "error", "message": msg}}

    def _state(self, phase, board, hint=None, hint_speak=False,
               hand_on_board=False, game_over_text=None,
               position_label="", loading_progress=1.0, detected_pieces=0) -> dict:
        with self._lock:
            ps       = self._player_side
            san_hist = list(self._san_history)
        return {
            "phase":            phase,
            "player_side":      "white" if ps == chess.WHITE else "black",
            "fen":              board.fen(),
            "turn":             "white" if board.turn == chess.WHITE else "black",
            "is_player_turn":   board.turn == ps,
            "move_count":       board.fullmove_number,
            "san_history":      san_hist,
            "hint":             hint,
            "hint_speak":       hint_speak,
            "hand_on_board":    hand_on_board,
            "game_over_text":   game_over_text,
            "position_label":   position_label,
            "loading_progress": loading_progress,
            "detected_pieces":  detected_pieces,
            "check":            board.is_check() and not board.is_game_over(),
        }

    @staticmethod
    def _fresh(cap, drain=1):
        for _ in range(drain):
            if not cap.grab():
                return False, None
        return cap.retrieve()

    @staticmethod
    def _find_engine() -> Optional[str]:
        import os, platform
        # 1. explicit env var (Docker-friendly)
        env = os.environ.get("STOCKFISH_PATH")
        if env and Path(env).exists():
            return env
        # 2. Windows default
        if platform.system() == "Windows":
            d = Path("C:/stockfish")
            if d.exists():
                for f in d.iterdir():
                    if f.is_file() and f.stem.lower().startswith("stockfish") \
                            and f.suffix.lower() == ".exe":
                        return str(f)
        # 3. Linux apt path + PATH search
        for candidate in ["/usr/games/stockfish", "/usr/bin/stockfish",
                          "/usr/local/bin/stockfish"]:
            if Path(candidate).exists():
                return candidate
        found = shutil.which("stockfish")
        return found

    def _load_corners(self, frame, xcorner, detector) -> np.ndarray:
        if xcorner is not None:
            try:
                dets = detector.detect_raw(frame)
                c    = auto_detect_corners(dets, xcorner, frame)
                if c is not None:
                    CORNERS_FILE.write_text(_json.dumps(c.tolist()))
                    return c
            except Exception:
                pass
        if CORNERS_FILE.exists():
            return np.array(_json.loads(CORNERS_FILE.read_text()), dtype=np.float32)
        h, w  = frame.shape[:2]
        pad   = min(h, w) // 8
        return np.float32([[pad, h-pad], [pad, pad], [w-pad, pad], [w-pad, h-pad]])

    def _recal(self, cap, detector, xcorner, old):
        ret, f = self._fresh(cap)
        if not ret:
            return old, compute_square_centers(old, (480, 640)), \
                   compute_crop_region(old), compute_board_quad(old)
        c = self._load_corners(f, xcorner, detector)
        detector.state[:] = 0; detector.initialized = False
        return c, compute_square_centers(c, f.shape), \
               compute_crop_region(c), compute_board_quad(c)

    @staticmethod
    def _over_text(board: chess.Board) -> str:
        if board.is_checkmate():
            return ("Black" if board.turn == chess.WHITE else "White") + " wins by checkmate"
        if board.is_stalemate():              return "Draw - stalemate"
        if board.is_insufficient_material():  return "Draw - insufficient material"
        if board.is_seventyfive_moves():      return "Draw - 75-move rule"
        if board.is_fivefold_repetition():    return "Draw - repetition"
        return "Game over"
