"""Chess AI Assistant — real-time Stockfish hints with visual + voice overlay.

Watches the board via camera, auto-detects moves exactly like record_game.py,
and lets the user press H at any time to get the best move for their side.
The hint is shown as a coloured square overlay + arrow on the live feed, and
spoken aloud via TTS.

Usage
-----
    python scripts/ai_assistant.py --white "Sam" --black "Opponent"
    python scripts/ai_assistant.py --side white --engine-path C:/stockfish/stockfish.exe
    python scripts/ai_assistant.py --select-corners --side black

Controls
--------
    H       Get best-move hint for your side
    ESC     Clear the current hint overlay
    R       Reset board to the starting position
    C       Recalibrate board corners
    Q       Quit and save PGN
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import chess
import cv2
import numpy as np

# ── project root on sys.path so both chess_vision and chess_ai are importable ─
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from chess_vision.board.detect import select_corners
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
from chess_ai.audio.tts import create_tts, NullTTS
from chess_ai.ui.hud import build_hud_panel

# ── paths ─────────────────────────────────────────────────────────────────────
MODEL_PATH         = _ROOT / "models" / "chesscam_pieces.onnx"
XCORNERS_MODEL_PATH = _ROOT / "models" / "chesscam_xcorners.onnx"
CORNERS_FILE       = _ROOT / "corners.json"
GAMES_DIR          = _ROOT / "games"

# H-key hint stays visible this many seconds
HINT_DURATION = 10.0

# Auto-undo timing (mirrors record_game.py)
UNDO_CHECK_DELAY = 0.5
UNDO_MAX_WINDOW  = 3.0

# Hand-detection thresholds
HAND_TRIGGER_DELAY    = 0.15
HAND_RATIO_THRESHOLD  = 0.5


# ── helpers ───────────────────────────────────────────────────────────────────

def _find_engine(cli_path: Optional[str]) -> Optional[Path]:
    if cli_path:
        p = Path(cli_path)
        if p.exists():
            return p
        found = shutil.which(cli_path)
        return Path(found) if found else None

    if platform.system() == "Windows":
        default_dir = Path("C:/stockfish")
        default_exe = default_dir / "stockfish.exe"
        if default_exe.exists():
            return default_exe
        if default_dir.exists():
            for f in default_dir.iterdir():
                if f.is_file() and f.stem.lower().startswith("stockfish") and f.suffix.lower() == ".exe":
                    return f

    found = shutil.which("stockfish")
    return Path(found) if found else None


def _read_fresh(cap: cv2.VideoCapture, drain: int = 1):
    for _ in range(drain):
        if not cap.grab():
            return False, None
    return cap.retrieve()


def _load_corners(
    frame: np.ndarray,
    force_select: bool,
    xcorner_det: Optional[XCornerDetector],
    detector: YoloPieceDetector,
) -> np.ndarray:
    if force_select:
        print("Click corners in order: a1, a8, h8, h1")
        corners = select_corners(frame)
        CORNERS_FILE.write_text(json.dumps(corners.tolist()))
        return corners

    if xcorner_det is not None:
        print("Auto-detecting board corners…")
        try:
            dets    = detector.detect_raw(frame)
            corners = auto_detect_corners(dets, xcorner_det, frame)
            if corners is not None:
                print(f"  Detected: {corners.astype(int).tolist()}")
                CORNERS_FILE.write_text(json.dumps(corners.tolist()))
                return corners
            print("  Auto-detection failed.")
        except Exception as exc:
            print(f"  Auto-detection error: {exc}")

    if CORNERS_FILE.exists():
        print(f"Using saved corners from {CORNERS_FILE}")
        return np.array(json.loads(CORNERS_FILE.read_text()), dtype=np.float32)

    print("No saved corners.  Click a1, a8, h8, h1.")
    corners = select_corners(frame)
    CORNERS_FILE.write_text(json.dumps(corners.tolist()))
    return corners


def _select_side_ui(cap: cv2.VideoCapture) -> chess.Color:
    """Show an OpenCV overlay asking the user to press W or B."""
    FONT = cv2.FONT_HERSHEY_SIMPLEX

    def _centered(frame, text, y, scale=0.9, color=(220, 220, 220), bold=False):
        h, w = frame.shape[:2]
        thick = 2 if bold else 1
        (tw, _), _ = cv2.getTextSize(text, FONT, scale, thick)
        cv2.putText(frame, text, ((w - tw) // 2, y), FONT, scale, color, thick, cv2.LINE_AA)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        h, w = frame.shape[:2]

        # Darken the live feed as background
        dark = frame.copy()
        cv2.rectangle(dark, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(dark, 0.70, frame, 0.30, 0, frame)

        _centered(frame, "CHESS AI ASSISTANT", h // 2 - 110,
                  scale=1.15, color=(50, 210, 210), bold=True)
        _centered(frame, "Select your side:", h // 2 - 40,
                  scale=0.75, color=(190, 190, 190))
        _centered(frame, "W  -  Play as White", h // 2 + 20,
                  scale=0.85, color=(230, 230, 230), bold=True)
        _centered(frame, "B  -  Play as Black", h // 2 + 78,
                  scale=0.85, color=(160, 160, 160), bold=True)
        _centered(frame, "Press W or B", h // 2 + 148,
                  scale=0.50, color=(100, 100, 100))

        cv2.imshow("Chess AI Assistant", frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("w"), ord("W")):
            return chess.WHITE
        if key in (ord("b"), ord("B")):
            return chess.BLACK


# ── position-confirm screen ───────────────────────────────────────────────────

def _confirm_position_ui(
    cap,
    detector,
    corners: np.ndarray,
    sq_centers: np.ndarray,
    crop_region,
    board_quad: np.ndarray,
) -> chess.Board:
    """Show the detected board position and let the user confirm before playing.

    The camera image cannot tell us whose turn it is, so the user picks it.
    Controls displayed on screen:
        W  — White to move
        B  — Black to move
        SPACE / ENTER — confirm and start
        R  — ignore detection, start from the standard opening position
    """
    from chess_ai.detection.board_state import infer_board_from_state, is_starting_position

    FONT     = cv2.FONT_HERSHEY_SIMPLEX
    turn     = chess.WHITE          # default; user can toggle
    board_ok: Optional[chess.Board] = None

    while True:
        ok, frame = _read_fresh(cap)
        if not ok:
            continue

        dets   = detector.detect_raw(frame, crop_region=crop_region)
        update = detector.detections_to_board(dets, sq_centers, board_quad)
        detector.update_state(update)

        candidate = infer_board_from_state(detector.state, turn=turn)
        if candidate is not None:
            board_ok = candidate

        display = frame.copy()
        draw_board_overlay(display, corners, dets, board_quad)

        h, w = display.shape[:2]

        # ── bottom info bar ───────────────────────────────────────────────────
        bar_h = 110
        bar   = display[h - bar_h:, :]
        overlay_bar = bar.copy()
        cv2.rectangle(overlay_bar, (0, 0), (w, bar_h), (15, 15, 15), -1)
        cv2.addWeighted(overlay_bar, 0.82, bar, 0.18, 0, bar)
        display[h - bar_h:, :] = bar

        y = h - bar_h + 22
        if board_ok is not None:
            pieces    = len([sq for sq in chess.SQUARES if board_ok.piece_at(sq)])
            is_start  = is_starting_position(board_ok)
            pos_label = "Starting position" if is_start else f"Mid-game detected  ({pieces} pieces)"
            lbl_color = (60, 220, 60) if is_start else (50, 200, 255)
            cv2.putText(display, pos_label, (12, y), FONT, 0.62, lbl_color, 1, cv2.LINE_AA)
            y += 26

            fen_str = board_ok.board_fen()
            if len(fen_str) > 46:
                fen_str = fen_str[:43] + "..."
            cv2.putText(display, fen_str, (12, y), FONT, 0.38, (130, 130, 130), 1, cv2.LINE_AA)
            y += 22

            turn_str   = "White" if turn == chess.WHITE else "Black"
            turn_color = (220, 220, 220) if turn == chess.WHITE else (140, 140, 140)
            cv2.putText(display, f"Turn: {turn_str} to move", (12, y),
                        FONT, 0.55, turn_color, 1, cv2.LINE_AA)
        else:
            cv2.putText(display, "Scanning board...", (12, y),
                        FONT, 0.58, (100, 100, 100), 1, cv2.LINE_AA)
            y += 48

        ctrl_y = h - 18
        cv2.putText(display,
                    "W=White turn   B=Black turn   SPACE=Confirm   R=Fresh start",
                    (12, ctrl_y), FONT, 0.40, (90, 90, 90), 1, cv2.LINE_AA)

        cv2.imshow("Chess AI Assistant", display)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("w"), ord("W")):
            turn = chess.WHITE
            if board_ok is not None:
                board_ok.turn = chess.WHITE

        elif key in (ord("b"), ord("B")):
            turn = chess.BLACK
            if board_ok is not None:
                board_ok.turn = chess.BLACK

        elif key in (ord(" "), 13):          # SPACE or ENTER
            if board_ok is not None:
                kind = "starting position" if is_starting_position(board_ok) else "detected position"
                print(f"Position confirmed: {kind}  FEN: {board_ok.fen()}")
                return board_ok
            # nothing detected yet — wait

        elif key in (ord("r"), ord("R")):
            print("Starting from standard opening position.")
            return chess.Board()

        elif key in (ord("q"), ord("Q")):
            return chess.Board()


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chess AI Assistant — real-time Stockfish hints",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--camera",       type=int,   default=0)
    parser.add_argument("--side",         choices=["white", "black"], default=None,
                        help="Your side.  If omitted, an on-screen selector is shown.")
    parser.add_argument("--white",        type=str,   default="Player")
    parser.add_argument("--black",        type=str,   default="Opponent")
    parser.add_argument("--select-corners", action="store_true",
                        help="Force manual corner click.")
    parser.add_argument("--engine-path",  type=str,   default=None,
                        help="Path to Stockfish binary.")
    parser.add_argument("--engine-depth", type=int,   default=15)
    parser.add_argument("--engine-time",  type=float, default=0.5,
                        help="Seconds Stockfish may spend per analysis.")
    parser.add_argument("--ema",          type=float, default=0.4,
                        help="EMA decay for piece-state smoothing (0–1).")
    parser.add_argument("--greedy-delay", type=float, default=1.0,
                        help="Seconds a move must stay top-candidate before firing.")
    parser.add_argument("--tts-rate",     type=int,   default=160,
                        help="Speech rate (words per minute).")
    parser.add_argument("--no-tts",       action="store_true",
                        help="Disable voice output.")
    parser.add_argument("--interval",     type=float, default=0.05,
                        help="Target seconds per loop iteration.")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        print(f"ERROR: model not found at {MODEL_PATH}")
        return

    # ── camera ────────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"ERROR: cannot open camera {args.camera}")
        return
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    print("Warming up camera…")
    for _ in range(20):
        cap.read()
    ret, frame = cap.read()
    if not ret:
        print("ERROR: failed to capture frame.")
        cap.release()
        return
    print(f"Camera ready: {frame.shape[1]}×{frame.shape[0]}")

    cv2.namedWindow("Chess AI Assistant", cv2.WINDOW_NORMAL)

    # ── side selection ────────────────────────────────────────────────────────
    if args.side == "white":
        player_side = chess.WHITE
    elif args.side == "black":
        player_side = chess.BLACK
    else:
        player_side = _select_side_ui(cap)

    side_label = "White" if player_side == chess.WHITE else "Black"
    print(f"Playing as: {side_label}")

    # ── YOLO detector + xcorners ──────────────────────────────────────────────
    print("Loading YOLO piece detector…")
    detector    = YoloPieceDetector(str(MODEL_PATH), ema_decay=args.ema)
    xcorner_det = XCornerDetector(str(XCORNERS_MODEL_PATH)) if XCORNERS_MODEL_PATH.exists() else None

    # ── board corners ─────────────────────────────────────────────────────────
    ret, frame = cap.read()  # fresh frame for corner detection
    corners     = _load_corners(frame, args.select_corners, xcorner_det, detector)
    sq_centers  = compute_square_centers(corners, frame.shape)
    crop_region = compute_crop_region(corners)
    board_quad  = compute_board_quad(corners)

    # ── Stockfish ─────────────────────────────────────────────────────────────
    engine_path = _find_engine(args.engine_path)
    engine: Optional[StockfishEngine] = None
    if engine_path:
        engine = StockfishEngine(
            str(engine_path),
            depth=args.engine_depth,
            think_time=args.engine_time,
        )
        engine.start()
        print(f"Stockfish: {engine_path}")
    else:
        print("WARNING: Stockfish not found.  H key disabled.")
        print("  Install it or set --engine-path <path>")

    # ── TTS ───────────────────────────────────────────────────────────────────
    tts = NullTTS() if args.no_tts else create_tts(rate=args.tts_rate)

    # ── EMA warmup ────────────────────────────────────────────────────────────
    print("Stabilising EMA (~1.5 s)…")
    for _ in range(30):
        time.sleep(args.interval)
        ok, f = _read_fresh(cap)
        if ok:
            upd = detector.detections_to_board(
                detector.detect_raw(f, crop_region=crop_region),
                sq_centers, board_quad,
            )
            detector.update_state(upd)

    occupied = int(np.sum(np.max(detector.state, axis=1) > 0.3))
    print(f"Scan complete — {occupied} squares look occupied")

    # ── position confirmation ─────────────────────────────────────────────────
    # Let the user see the detected position and confirm before tracking starts.
    # This handles mid-game starts: the board is already partly played and the
    # system infers the current position from the YOLO state matrix.
    print("Showing position confirm screen…  SPACE=confirm  R=fresh start")
    board = _confirm_position_ui(cap, detector, corners, sq_centers, crop_region, board_quad)

    print()
    print("=== CHESS AI ASSISTANT ===")
    print(f"  Side: {side_label}  |  H=Hint  ESC=Clear  R=Reset  C=Corners  Q=Quit")
    print(f"  FEN : {board.fen()}")
    print()
    move_history:      list[chess.Move]  = []
    san_history:       list[str]         = []
    move_data_history: list              = []
    move_detector      = MoveDetectorV2(greedy_delay=args.greedy_delay)

    current_hint:  Optional[EngineResult] = None
    hint_expiry:   float                  = 0.0

    greedy_pending   = False
    last_fire_time   = 0.0
    hand_low_start:  Optional[float] = None

    GAMES_DIR.mkdir(exist_ok=True)
    session_ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")

    try:
        while True:
            loop_start = time.monotonic()

            ok, frame = _read_fresh(cap)
            if not ok:
                continue

            # ── detection ────────────────────────────────────────────────────
            dets   = detector.detect_raw(frame, crop_region=crop_region)
            update = detector.detections_to_board(dets, sq_centers, board_quad)

            # Hand detection — freeze EMA while a hand is over the board
            expected  = len([sq for sq in chess.SQUARES if board.piece_at(sq)])
            detected  = int(np.sum(np.max(update, axis=1) > 0.3))
            now_mono  = time.monotonic()

            if detected < expected * HAND_RATIO_THRESHOLD:
                if hand_low_start is None:
                    hand_low_start = now_mono
                hand_on_board = (now_mono - hand_low_start) >= HAND_TRIGGER_DELAY
            else:
                hand_low_start = None
                hand_on_board  = False

            if not hand_on_board:
                detector.update_state(update)

            game_over      = board.is_game_over()
            is_player_turn = board.turn == player_side
            hint_active    = current_hint is not None and time.time() < hint_expiry

            # ── render ───────────────────────────────────────────────────────
            display = frame.copy()
            draw_board_overlay(display, corners, dets, board_quad)  # always on
            if hint_active:
                draw_move_overlay(display, corners, current_hint.move)

            hud = build_hud_panel(
                frame_height  = frame.shape[0],
                player_side   = player_side,
                board         = board,
                engine_result = current_hint if hint_active else None,
                is_player_turn= is_player_turn,
                hand_on_board = hand_on_board,
                san_history   = san_history,
            )
            cv2.imshow("Chess AI Assistant", np.hstack([display, hud]))

            # ── key handling ─────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break

            elif key in (ord("h"), ord("H")):
                current_hint, hint_expiry = _handle_hint(
                    engine        = engine,
                    board         = board,
                    tts           = tts,
                    is_player_turn= is_player_turn,
                    player_side   = player_side,
                    engine_depth  = args.engine_depth,
                )

            elif key == 27:   # ESC
                current_hint = None
                hint_expiry  = 0.0

            elif key in (ord("r"), ord("R")):
                board = chess.Board()
                move_history.clear()
                san_history.clear()
                move_data_history.clear()
                greedy_pending = False
                last_fire_time = 0.0
                hand_low_start = None
                current_hint   = None
                hint_expiry    = 0.0
                detector.state[:] = 0
                detector.initialized = False
                move_detector = MoveDetectorV2(greedy_delay=args.greedy_delay)
                print("Board reset to starting position.")

            elif key in (ord("c"), ord("C")):
                ok_c, calib = _read_fresh(cap)
                new_corners = None
                if ok_c and xcorner_det is not None:
                    try:
                        full_dets   = detector.detect_raw(calib)
                        candidate   = auto_detect_corners(
                            full_dets, xcorner_det, calib, existing_corners=corners)
                        if candidate is not None:
                            new_corners = candidate
                    except Exception as exc:
                        print(f"Auto-detect failed: {exc}")
                if new_corners is None and ok_c:
                    try:
                        new_corners = select_corners(calib)
                    except KeyboardInterrupt:
                        new_corners = None
                if new_corners is not None:
                    corners     = new_corners
                    sq_centers  = compute_square_centers(corners, calib.shape)
                    crop_region = compute_crop_region(corners)
                    board_quad  = compute_board_quad(corners)
                    CORNERS_FILE.write_text(json.dumps(corners.tolist()))
                    detector.state[:] = 0
                    detector.initialized = False
                    hand_low_start = None
                    print("Corners recalibrated.")

            if game_over or hand_on_board:
                _sleep_remaining(loop_start, args.interval)
                continue

            # ── auto-undo ────────────────────────────────────────────────────
            if greedy_pending and (time.monotonic() - last_fire_time) >= UNDO_CHECK_DELAY:
                last_data = move_data_history[-1]

                if should_undo(detector.state, last_data):
                    # Overshoot rescue: check whether the player has already
                    # played the next move before the confirm window closed.
                    rescue_data  = None
                    rescue_score = float("-inf")
                    second_score = float("-inf")
                    for m2 in board.legal_moves:
                        d2 = get_move_data(board, m2)
                        s2 = calculate_score(detector.state, d2)
                        if s2 > rescue_score:
                            second_score = rescue_score
                            rescue_score = s2
                            rescue_data  = d2
                        elif s2 > second_score:
                            second_score = s2

                    if (rescue_data is not None
                            and rescue_score >= MoveDetectorV2.MIN_SCORE
                            and rescue_score - second_score >= MoveDetectorV2.SCORE_MARGIN):
                        rescue_move = board.parse_san(rescue_data.san)
                        board.push(rescue_move)
                        move_history.append(rescue_move)
                        san_history.append(rescue_data.san)
                        move_data_history.append(rescue_data)
                        last_fire_time = time.monotonic()
                        current_hint   = None
                        hint_expiry    = 0.0
                        _sleep_remaining(loop_start, args.interval)
                        continue

                    board.pop()
                    move_history.pop()
                    san_history.pop()
                    move_data_history.pop()
                    greedy_pending = False
                    move_detector.mark_undone(last_data.san)
                    _sleep_remaining(loop_start, args.interval)
                    continue

                elif (time.monotonic() - last_fire_time) >= UNDO_MAX_WINDOW:
                    greedy_pending = False   # permanently confirmed

            # ── move detection ────────────────────────────────────────────────
            san = move_detector.detect_move(board, detector.state)
            if san is None:
                _sleep_remaining(loop_start, args.interval)
                continue

            try:
                move = board.parse_san(san)
            except Exception as exc:
                print(f"[detect] dropping invalid SAN '{san}': {exc}")
                _sleep_remaining(loop_start, args.interval)
                continue

            move_data = get_move_data(board, move)
            board.push(move)
            move_history.append(move)
            san_history.append(san)
            move_data_history.append(move_data)
            last_fire_time = time.monotonic()
            greedy_pending = True

            # Clear hint when a move is confirmed — board changed
            current_hint = None
            hint_expiry  = 0.0

            print(f"  Move {board.fullmove_number - 1}: {san}")
            _sleep_remaining(loop_start, args.interval)

    except KeyboardInterrupt:
        print("\nStopped.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        if engine:
            engine.stop()
        tts.stop()
        _save_pgn(move_history, board, args, session_ts)


# ── hint handling ─────────────────────────────────────────────────────────────

def _handle_hint(
    *,
    engine: Optional[StockfishEngine],
    board: chess.Board,
    tts,
    is_player_turn: bool,
    player_side: chess.Color,
    engine_depth: int,
) -> tuple[Optional[EngineResult], float]:
    """Compute and announce a Stockfish hint.

    Returns (result, expiry_timestamp).  Returns (None, 0) if no hint is
    available or it is not the player's turn.
    """
    if engine is None:
        print("Stockfish is not available. Install it or set --engine-path.")
        tts.say("Engine not available")
        return None, 0.0

    if board.is_game_over():
        tts.say("The game is already over")
        return None, 0.0

    if not is_player_turn:
        opp = "Black" if player_side == chess.WHITE else "White"
        msg = f"It is {opp}'s turn"
        print(msg)
        tts.say(msg)
        return None, 0.0

    print(f"Computing best move (depth={engine_depth})…")
    result = engine.get_best_move(board)
    if result is None:
        print("Engine returned no move.")
        tts.say("No suggestion available")
        return None, 0.0

    print(f"  Best: {result.san}  —  {result.human_text}")
    if result.eval_label:
        print(f"  {result.eval_label}  |  Confidence: {result.confidence_pct:.0f}%")

    tts.say(result.human_text)
    return result, time.time() + HINT_DURATION


# ── PGN export ────────────────────────────────────────────────────────────────

def _save_pgn(
    move_history: list[chess.Move],
    board: chess.Board,
    args: argparse.Namespace,
    session_ts: str,
) -> None:
    if not move_history:
        print("\nNo moves recorded — PGN not saved.")
        return

    if board.is_checkmate():
        result = "0-1" if board.turn == chess.WHITE else "1-0"
    elif board.is_game_over():
        result = "1/2-1/2"
    else:
        result = "*"

    pgn = generate_pgn(move_history, white_name=args.white, black_name=args.black, result=result)

    pgn_path = GAMES_DIR / f"{session_ts}_{args.white}_vs_{args.black}_ai.pgn"
    save_pgn(pgn, pgn_path)

    print(f"\nGame saved: {pgn_path}")
    print(f"Moves: {len(move_history)}  |  Result: {result}")


# ── loop timing helper ────────────────────────────────────────────────────────

def _sleep_remaining(loop_start: float, interval: float) -> None:
    elapsed   = time.monotonic() - loop_start
    remaining = interval - elapsed
    if remaining > 0:
        time.sleep(remaining)


if __name__ == "__main__":
    main()
