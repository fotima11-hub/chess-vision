"""Stockfish engine wrapper with human-readable move descriptions.

Thin layer over python-chess's UCI engine interface. Returns EngineResult
objects that carry both the raw move and a natural-language description
suitable for TTS announcement.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

import chess
import chess.engine

logger = logging.getLogger(__name__)

_PIECE_NAMES: dict[int, str] = {
    chess.PAWN: "pawn",
    chess.KNIGHT: "knight",
    chess.BISHOP: "bishop",
    chess.ROOK: "rook",
    chess.QUEEN: "queen",
    chess.KING: "king",
}


@dataclass
class EngineResult:
    """Result of a single Stockfish analysis."""

    move: chess.Move
    san: str                      # SAN at the time of suggestion
    score_cp: Optional[int]       # centipawns (positive = good for the side to move)
    mate_in: Optional[int]        # None if not a forced mate
    human_text: str               # natural language description for TTS

    @property
    def confidence_pct(self) -> float:
        """Rough 0–100 confidence derived from the eval score.

        Maps centipawn advantage via a sigmoid so that:
          0 cp  → 50 %   (equal position)
         ±300 cp → ~82 %
         ±500 cp → ~92 %
          mate  → 100 %
        """
        if self.mate_in is not None:
            return 100.0
        if self.score_cp is None:
            return 50.0
        return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-self.score_cp / 200.0)) - 1.0)

    @property
    def eval_label(self) -> str:
        if self.mate_in is not None:
            sign = "+" if self.mate_in > 0 else "-"
            return f"Mate in {abs(self.mate_in)}"
        if self.score_cp is not None:
            sign = "+" if self.score_cp >= 0 else ""
            return f"Eval: {sign}{self.score_cp / 100:.1f}"
        return ""


class StockfishEngine:
    """Synchronous Stockfish wrapper that analyses positions on demand."""

    def __init__(
        self,
        engine_path: str,
        depth: int = 15,
        think_time: float = 0.5,
    ) -> None:
        self.engine_path = engine_path
        self.depth = depth
        self.think_time = think_time
        self._engine: Optional[chess.engine.SimpleEngine] = None

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._engine = chess.engine.SimpleEngine.popen_uci(self.engine_path)
        logger.info("Stockfish started: %s", self.engine_path)

    def stop(self) -> None:
        if self._engine:
            try:
                self._engine.quit()
            except Exception:
                pass
            self._engine = None

    def __enter__(self) -> "StockfishEngine":
        self.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop()

    # ── analysis ──────────────────────────────────────────────────────────────

    def get_best_move(self, board: chess.Board) -> Optional[EngineResult]:
        """Return the best move for the side to move, or None on failure."""
        if self._engine is None or board.is_game_over():
            return None

        try:
            info = self._engine.analyse(
                board,
                chess.engine.Limit(depth=self.depth, time=self.think_time),
            )
        except Exception as exc:
            logger.error("Engine analysis failed: %s", exc)
            return None

        pv = info.get("pv", [])
        if not pv:
            return None

        move = pv[0]
        san = board.san(move)

        score_cp: Optional[int] = None
        mate_in: Optional[int] = None
        raw_score = info.get("score")
        if raw_score is not None:
            pov = raw_score.pov(board.turn)
            if pov.is_mate():
                mate_in = pov.mate()
            else:
                score_cp = pov.score()

        human_text = _move_to_human(board, move)
        return EngineResult(
            move=move,
            san=san,
            score_cp=score_cp,
            mate_in=mate_in,
            human_text=human_text,
        )


# ── helpers ───────────────────────────────────────────────────────────────────

def _move_to_human(board: chess.Board, move: chess.Move) -> str:
    """Return a natural-language description of a move for TTS."""
    piece = board.piece_at(move.from_square)
    if piece is None:
        return board.san(move)

    from_name = chess.square_name(move.from_square)
    to_name = chess.square_name(move.to_square)
    piece_name = _PIECE_NAMES.get(piece.piece_type, "piece")

    if board.is_kingside_castling(move):
        return "Castle kingside"
    if board.is_queenside_castling(move):
        return "Castle queenside"

    if move.promotion:
        promo = _PIECE_NAMES.get(move.promotion, "queen")
        return f"Move {piece_name} from {from_name} to {to_name}, promote to {promo}"

    captured = board.piece_at(move.to_square)
    if captured:
        cap_name = _PIECE_NAMES.get(captured.piece_type, "piece")
        return f"Move {piece_name} from {from_name} to {to_name}, capture {cap_name}"

    return f"Move the {piece_name} from {from_name} to {to_name}"
