"""Board state helpers for the AI assistant.

Wraps a python-chess Board with player-side context and convenience
properties consumed by the HUD and engine modules.
"""

from __future__ import annotations

from typing import Optional

import chess
import numpy as np
from dataclasses import dataclass, field

# Same ordering as chess_vision/inference/yolo_detect.py
_YOLO_CLASSES = ["b", "k", "n", "p", "q", "r", "B", "K", "N", "P", "Q", "R"]

# FEN character for each YOLO class index
_YOLO_TO_FEN = dict(enumerate(_YOLO_CLASSES))


def infer_board_from_state(
    state: np.ndarray,
    turn: chess.Color = chess.WHITE,
    threshold: float = 0.28,
) -> Optional[chess.Board]:
    """Build a chess.Board from a smoothed 64x12 EMA state matrix.

    Returns None if the detected position is not legal (e.g. a king is missing).
    The *turn* parameter sets whose move it is — callers must supply this since
    it cannot be inferred from the board image alone.
    """
    fen_rows: list[str] = []
    for rank in range(7, -1, -1):          # rank 8 → rank 1
        row = ""
        empty = 0
        for file in range(8):              # a-file → h-file
            sq = rank * 8 + file
            conf = float(np.max(state[sq]))
            if conf >= threshold:
                if empty:
                    row += str(empty)
                    empty = 0
                row += _YOLO_TO_FEN[int(np.argmax(state[sq]))]
            else:
                empty += 1
        if empty:
            row += str(empty)
        fen_rows.append(row)

    board_fen = "/".join(fen_rows)
    turn_char = "w" if turn == chess.WHITE else "b"
    fen = f"{board_fen} {turn_char} - - 0 1"

    try:
        board = chess.Board(fen)
        if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
            return None
        return board
    except Exception:
        return None


def is_starting_position(board: chess.Board) -> bool:
    """Return True if *board* matches the standard chess starting position."""
    return board.board_fen() == chess.STARTING_FEN.split()[0]


@dataclass
class AssistantState:
    """Live game state + player-side context."""

    board: chess.Board
    player_side: chess.Color
    san_history: list[str] = field(default_factory=list)

    # ── convenience ───────────────────────────────────────────────────────────

    @property
    def fen(self) -> str:
        return self.board.fen()

    @property
    def position_fen(self) -> str:
        """FEN piece-placement field only (no clocks / side-to-move)."""
        return self.board.fen().split()[0]

    @property
    def is_player_turn(self) -> bool:
        return self.board.turn == self.player_side

    @property
    def player_label(self) -> str:
        return "White" if self.player_side == chess.WHITE else "Black"

    @property
    def turn_label(self) -> str:
        return "White" if self.board.turn == chess.WHITE else "Black"

    @property
    def game_over_text(self) -> str | None:
        if not self.board.is_game_over():
            return None
        if self.board.is_checkmate():
            winner = "Black" if self.board.turn == chess.WHITE else "White"
            return f"CHECKMATE — {winner} wins"
        if self.board.is_stalemate():
            return "STALEMATE"
        if self.board.is_insufficient_material():
            return "DRAW — insufficient material"
        if self.board.is_seventyfive_moves():
            return "DRAW — 75-move rule"
        if self.board.is_fivefold_repetition():
            return "DRAW — fivefold repetition"
        return "GAME OVER"

    # ── move tracking helpers ─────────────────────────────────────────────────

    def push_san(self, san: str) -> chess.Move:
        move = self.board.parse_san(san)
        self.board.push(move)
        self.san_history.append(san)
        return move

    def pop(self) -> None:
        self.board.pop()
        if self.san_history:
            self.san_history.pop()

    def reset(self) -> None:
        self.board = chess.Board()
        self.san_history.clear()
