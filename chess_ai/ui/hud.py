"""Minimal professional HUD panel for the Chess AI Assistant.

build_hud_panel() creates a fixed-width sidebar that is hstack'd onto the
right of the camera frame.  All drawing happens on the panel, so the camera
image itself is never modified here.

Layout
------
  Title bar
  ─────────
  Your side / turn indicator
  Move counter
  In-check warning (if applicable)
  Game-over label (if applicable)
  ─────────
  FEN (position part only, truncated)
  ─────────
  Best-move section
    SAN notation (large)
    Natural-language description (wrapped)
    Eval + confidence bar
  ─────────
  Recent moves
  ─────────
  Controls cheatsheet
"""

from __future__ import annotations

from typing import Optional

import chess
import cv2
import numpy as np

from chess_ai.engine.stockfish_engine import EngineResult

# ── layout constants ──────────────────────────────────────────────────────────
PANEL_W    = 340
PAD        = 14          # left/right margin inside the panel
LINE_H     = 26          # normal line height
SMALL_H    = 20          # small/compact line height

# ── colour palette (BGR) ──────────────────────────────────────────────────────
BG          = (22,  22,  22)
DIVIDER     = (65,  65,  65)
C_TITLE     = (50,  210, 210)
C_WHITE_SQ  = (230, 230, 230)
C_BLACK_SQ  = (170, 170, 170)
C_GREEN     = (70,  210, 70)
C_YELLOW    = (50,  200, 200)
C_RED       = (70,  70,  220)
C_ORANGE    = (40,  160, 240)
C_MUTED     = (120, 120, 120)
C_FAINT     = (80,  80,  80)

FONT     = cv2.FONT_HERSHEY_SIMPLEX
FONT_M   = cv2.FONT_HERSHEY_DUPLEX


def _put(panel: np.ndarray, text: str, x: int, y: int,
         color=C_WHITE_SQ, scale: float = 0.55, bold: bool = False) -> None:
    thick = 2 if bold else 1
    cv2.putText(panel, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def _divider(panel: np.ndarray, y: int) -> None:
    h, w = panel.shape[:2]
    cv2.line(panel, (PAD, y), (w - PAD, y), DIVIDER, 1)


def _wrap_text(text: str, max_chars: int) -> list[str]:
    """Split *text* into lines of at most *max_chars* characters."""
    words  = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [text[:max_chars]]


def _confidence_bar(panel: np.ndarray, x: int, y: int, width: int,
                    height: int, pct: float) -> None:
    """Draw a horizontal fill bar (0–100 %)."""
    bg_rect = (x, y - height, x + width, y)
    cv2.rectangle(panel, bg_rect[:2], bg_rect[2:], (40, 40, 40), -1)

    fill_w = int(width * pct / 100.0)
    if fill_w > 0:
        if pct >= 70:
            bar_color = C_GREEN
        elif pct >= 45:
            bar_color = C_YELLOW
        else:
            bar_color = C_RED
        cv2.rectangle(panel, (x, y - height), (x + fill_w, y), bar_color, -1)

    cv2.rectangle(panel, bg_rect[:2], bg_rect[2:], DIVIDER, 1)


def _side_color(side: chess.Color):
    return C_WHITE_SQ if side == chess.WHITE else C_BLACK_SQ


# ── public API ────────────────────────────────────────────────────────────────

def build_hud_panel(
    frame_height: int,
    player_side: chess.Color,
    board: chess.Board,
    engine_result: Optional[EngineResult],
    is_player_turn: bool,
    hand_on_board: bool = False,
    san_history: Optional[list[str]] = None,
) -> np.ndarray:
    """Return a (frame_height × PANEL_W) BGR panel ready to hstack onto the frame."""
    panel = np.full((frame_height, PANEL_W, 3), BG, dtype=np.uint8)

    y = 36

    # ── title ─────────────────────────────────────────────────────────────────
    _put(panel, "Chess AI Assistant", PAD, y, color=C_TITLE, scale=0.65, bold=True)
    y += LINE_H + 4
    _divider(panel, y);  y += 12

    # ── side + turn indicator ─────────────────────────────────────────────────
    side_label = "White" if player_side == chess.WHITE else "Black"
    _put(panel, f"Your side:  {side_label}", PAD, y,
         color=_side_color(player_side), scale=0.55)
    y += LINE_H

    if board.is_game_over():
        status_text  = _game_over_text(board)
        status_color = C_ORANGE
        bold_status  = True
    elif hand_on_board:
        status_text  = "HAND DETECTED"
        status_color = C_RED
        bold_status  = True
    elif is_player_turn:
        status_text  = "YOUR TURN"
        status_color = C_GREEN
        bold_status  = True
    else:
        opp = "White" if player_side == chess.BLACK else "Black"
        status_text  = f"{opp}'s turn..."
        status_color = C_MUTED
        bold_status  = False

    _put(panel, status_text, PAD, y, color=status_color, scale=0.6, bold=bold_status)
    y += LINE_H

    if board.is_check() and not board.is_game_over():
        _put(panel, "CHECK!", PAD, y, color=C_ORANGE, scale=0.55, bold=True)
        y += LINE_H

    move_no = board.fullmove_number
    _put(panel, f"Move: {move_no}", PAD, y, color=C_MUTED, scale=0.50)
    y += LINE_H + 4

    _divider(panel, y);  y += 12

    # ── FEN display ───────────────────────────────────────────────────────────
    _put(panel, "Position:", PAD, y, color=C_FAINT, scale=0.45)
    y += SMALL_H
    fen_pos = board.fen().split()[0]
    if len(fen_pos) > 34:
        fen_pos = fen_pos[:31] + "..."
    _put(panel, fen_pos, PAD, y, color=(90, 90, 90), scale=0.38)
    y += SMALL_H + 8
    _divider(panel, y);  y += 12

    # ── best-move section ─────────────────────────────────────────────────────
    _put(panel, "Best Move", PAD, y, color=C_YELLOW, scale=0.60, bold=True)
    y += LINE_H + 2

    if engine_result is not None:
        # SAN in large font
        _put(panel, engine_result.san, PAD, y, color=C_GREEN, scale=1.0, bold=True)
        y += int(LINE_H * 1.6)

        # Natural-language description (wrapped)
        desc_lines = _wrap_text(engine_result.human_text, 34)
        for line in desc_lines:
            _put(panel, line, PAD, y, color=C_WHITE_SQ, scale=0.45)
            y += SMALL_H
        y += 6

        # Eval label
        if engine_result.eval_label:
            _put(panel, engine_result.eval_label, PAD, y, color=C_MUTED, scale=0.50)
            y += SMALL_H

        # Confidence bar + percentage
        conf = engine_result.confidence_pct
        bar_w = PANEL_W - 2 * PAD - 50
        _confidence_bar(panel, PAD, y + 14, bar_w, 10, conf)
        _put(panel, f"{conf:.0f}%", PAD + bar_w + 6, y + 12,
             color=C_GREEN if conf >= 70 else C_YELLOW, scale=0.50)
        y += 22

    else:
        hint_key = "H"
        msg = f"Press {hint_key} to get a hint"
        if not is_player_turn:
            msg = "Wait for your turn..."
        _put(panel, msg, PAD, y, color=C_MUTED, scale=0.50)
        y += LINE_H

    y += 6
    _divider(panel, y);  y += 12

    # ── recent moves ──────────────────────────────────────────────────────────
    if san_history:
        _put(panel, "Moves:", PAD, y, color=C_FAINT, scale=0.45)
        y += SMALL_H

        # Build move-pair lines (1. e4 e5   2. Nf3 Nc6 …)
        pairs: list[str] = []
        for i, san in enumerate(san_history):
            if i % 2 == 0:
                pairs.append(f"{i // 2 + 1}. {san}")
            else:
                pairs[-1] += f"  {san}"

        available_h = frame_height - y - 80   # leave room for controls
        max_shown   = max(1, available_h // SMALL_H)
        visible     = pairs[-max_shown:]

        for j, line in enumerate(visible):
            is_last = (j == len(visible) - 1)
            _put(panel, line, PAD, y,
                 color=C_GREEN if is_last else C_MUTED,
                 scale=0.48,
                 bold=is_last)
            y += SMALL_H

    # ── controls ──────────────────────────────────────────────────────────────
    ctrl_y = frame_height - 82
    if ctrl_y > y + 10:
        _divider(panel, ctrl_y - 8)
        _put(panel, "H - hint     ESC - clear hint", PAD, ctrl_y,
             color=C_FAINT, scale=0.42)
        _put(panel, "R - reset    C - corners",     PAD, ctrl_y + SMALL_H,
             color=C_FAINT, scale=0.42)
        _put(panel, "Q - quit",                     PAD, ctrl_y + SMALL_H * 2,
             color=C_FAINT, scale=0.42)

    return panel


# ── helpers ───────────────────────────────────────────────────────────────────

def _game_over_text(board: chess.Board) -> str:
    if board.is_checkmate():
        winner = "Black" if board.turn == chess.WHITE else "White"
        return f"CHECKMATE - {winner} wins"
    if board.is_stalemate():
        return "STALEMATE"
    if board.is_insufficient_material():
        return "DRAW"
    if board.is_seventyfive_moves():
        return "DRAW (75 moves)"
    if board.is_fivefold_repetition():
        return "DRAW (repetition)"
    return "GAME OVER"
