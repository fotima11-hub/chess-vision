"""Real-time move overlay drawn on the live camera feed.

Coordinate system
-----------------
Corners are always stored in [a1, a8, h8, h1] order (same convention as
chess_vision/board/detect.py).  The ideal board space used internally is
an 800×800 grid where:
  a1 → (0, 800)   (bottom-left)
  a8 → (0, 0)     (top-left)
  h8 → (800, 0)   (top-right)
  h1 → (800, 800) (bottom-right)

A homography projects from this ideal space to the actual camera image,
correctly handling perspective.

Square index = rank * 8 + file  (matching python-chess and compute_square_centers)
"""

from __future__ import annotations

from typing import Tuple

import chess
import cv2
import numpy as np

# ── colour palette (BGR) ──────────────────────────────────────────────────────
_COLOR_FROM  = (50,  220, 50)    # green  — piece to pick up
_COLOR_TO    = (50,  50,  220)   # red    — destination
_COLOR_ARROW = (0,   210, 210)   # yellow-cyan — arrow
_ALPHA       = 0.45              # opacity of filled square highlights


# ── homography ────────────────────────────────────────────────────────────────

def _build_homography(corners: np.ndarray) -> np.ndarray:
    """Homography from ideal 800×800 board space → image pixel space."""
    ideal = np.float32([[0, 800], [0, 0], [800, 0], [800, 800]])  # a1,a8,h8,h1
    img   = np.float32(corners).reshape(4, 2)
    H, _  = cv2.findHomography(ideal, img)
    return H


def _ideal_square_corners(square: chess.Square) -> np.ndarray:
    """Four corners of *square* in ideal 800×800 board space, shape (4, 2)."""
    f  = chess.square_file(square)   # 0=a … 7=h
    r  = chess.square_rank(square)   # 0=rank1 … 7=rank8
    x0 = float(f * 100)
    x1 = float((f + 1) * 100)
    # y=0 is rank 8 (top), y=800 is rank 1 (bottom)
    y0 = float((7 - r) * 100)
    y1 = float((7 - r + 1) * 100)
    return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def _project_square(H: np.ndarray, square: chess.Square) -> np.ndarray:
    """Project a square's corners to image space.  Returns (4, 2) int32."""
    pts  = _ideal_square_corners(square).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(pts, H)
    return proj.reshape(4, 2).astype(np.int32)


def _project_center(H: np.ndarray, square: chess.Square) -> Tuple[int, int]:
    """Project the centre of *square* to image space."""
    f  = chess.square_file(square)
    r  = chess.square_rank(square)
    cx = (f + 0.5) * 100.0
    cy = (7 - r + 0.5) * 100.0
    pt = np.float32([[[cx, cy]]])
    proj = cv2.perspectiveTransform(pt, H)
    return int(proj[0, 0, 0]), int(proj[0, 0, 1])


def _sq_pixel_size(H: np.ndarray) -> int:
    """Estimate the average square side-length in pixels (for line thickness)."""
    a1_c = _project_center(H, chess.A1)
    b1_c = _project_center(H, chess.B1)
    return max(20, int(np.linalg.norm(np.array(b1_c) - np.array(a1_c))))


# ── public API ────────────────────────────────────────────────────────────────

def draw_move_overlay(
    frame: np.ndarray,
    corners: np.ndarray,
    move: chess.Move,
    alpha: float = _ALPHA,
) -> np.ndarray:
    """Draw highlight squares and an arrow for *move* on *frame* (in-place).

    Parameters
    ----------
    frame:   BGR camera frame, modified in-place and returned.
    corners: Board corners [a1, a8, h8, h1] in image pixel space, shape (4, 2).
    move:    The chess.Move to visualise.
    alpha:   Opacity of the filled square overlays (0 = invisible, 1 = opaque).
    """
    H = _build_homography(corners)

    from_pts = _project_square(H, move.from_square)
    to_pts   = _project_square(H, move.to_square)

    # Filled semi-transparent highlight
    blend = frame.copy()
    cv2.fillPoly(blend, [from_pts], _COLOR_FROM)
    cv2.fillPoly(blend, [to_pts],   _COLOR_TO)
    cv2.addWeighted(blend, alpha, frame, 1.0 - alpha, 0, frame)

    # Solid square outlines on top (always fully opaque)
    sq_px    = _sq_pixel_size(H)
    outline  = max(2, sq_px // 20)
    cv2.polylines(frame, [from_pts], True, _COLOR_FROM, outline, cv2.LINE_AA)
    cv2.polylines(frame, [to_pts],   True, _COLOR_TO,   outline, cv2.LINE_AA)

    # Arrow from centre to centre
    from_c = _project_center(H, move.from_square)
    to_c   = _project_center(H, move.to_square)

    dist       = max(1, np.linalg.norm(np.array(to_c) - np.array(from_c)))
    tip_len    = float(np.clip(sq_px * 0.5 / dist, 0.10, 0.40))
    arrow_thick = max(3, sq_px // 8)

    cv2.arrowedLine(frame, from_c, to_c, _COLOR_ARROW, arrow_thick,
                    cv2.LINE_AA, tipLength=tip_len)

    # Square-name labels near highlights (small, always readable)
    font      = cv2.FONT_HERSHEY_SIMPLEX
    font_sc   = max(0.35, sq_px / 120)
    lbl_thick = 1

    from_name = chess.square_name(move.from_square)
    to_name   = chess.square_name(move.to_square)

    # Place label above the square's top edge
    from_top = tuple(from_pts[np.argmin(from_pts[:, 1])])  # highest y point
    to_top   = tuple(to_pts[np.argmin(to_pts[:, 1])])

    cv2.putText(frame, from_name,
                (from_top[0] - 5, from_top[1] - 6),
                font, font_sc, _COLOR_FROM, lbl_thick, cv2.LINE_AA)
    cv2.putText(frame, to_name,
                (to_top[0] - 5, to_top[1] - 6),
                font, font_sc, _COLOR_TO, lbl_thick, cv2.LINE_AA)

    return frame


# ── piece letter map (uppercase display for both colours) ────────────────────
_PIECE_LETTER = {
    'p': 'P', 'n': 'N', 'b': 'B', 'r': 'R', 'q': 'Q', 'k': 'K',
    'P': 'P', 'N': 'N', 'B': 'B', 'R': 'R', 'Q': 'Q', 'K': 'K',
}
_CORNER_LABELS = ['a1', 'a8', 'h8', 'h1']


def _point_in_quad(px: float, py: float, quad: np.ndarray) -> bool:
    """Cross-product inside-test for a convex quadrilateral."""
    n = len(quad)
    crosses = []
    for i in range(n):
        x1, y1 = quad[i]
        x2, y2 = quad[(i + 1) % n]
        crosses.append((x2 - x1) * (py - y1) - (y2 - y1) * (px - x1))
    return all(c >= 0 for c in crosses) or all(c <= 0 for c in crosses)


def draw_board_overlay(
    frame: np.ndarray,
    corners: np.ndarray,
    detections: list,
    board_quad: np.ndarray | None = None,
    min_conf: float = 0.25,
) -> np.ndarray:
    """Always-on compact overlay: board outline, corner labels, piece dots.

    Parameters
    ----------
    frame:      BGR camera frame, modified in-place and returned.
    corners:    Board corners [a1, a8, h8, h1] in image space, shape (4, 2).
    detections: Raw YOLO detections (list of dicts with cx/cy/w/h/class_name/confidence).
    board_quad: Optional pre-computed board quad for point-in-quad filtering.
    min_conf:   Minimum detection confidence to display.
    """
    corners_arr = np.asarray(corners).reshape(4, 2)
    pts = corners_arr.astype(np.int32)
    quad = board_quad if board_quad is not None else corners_arr.astype(np.float32)

    H = _build_homography(corners_arr)
    sq_px = _sq_pixel_size(H)

    # ── board outline (semi-transparent) ─────────────────────────────────────
    border_overlay = frame.copy()
    for i in range(4):
        cv2.line(border_overlay, tuple(pts[i]), tuple(pts[(i + 1) % 4]),
                 (0, 200, 80), 2, cv2.LINE_AA)
    cv2.addWeighted(border_overlay, 0.75, frame, 0.25, 0, frame)

    # ── corner markers ────────────────────────────────────────────────────────
    cx_mid = int(np.mean(pts[:, 0]))
    cy_mid = int(np.mean(pts[:, 1]))
    font   = cv2.FONT_HERSHEY_SIMPLEX

    for i, (pt, lbl) in enumerate(zip(pts, _CORNER_LABELS)):
        x, y = int(pt[0]), int(pt[1])

        # small filled square
        cv2.rectangle(frame, (x - 6, y - 6), (x + 6, y + 6), (0, 180, 255), -1)
        cv2.rectangle(frame, (x - 6, y - 6), (x + 6, y + 6), (0, 0, 0), 1)

        # label placed away from the board centre
        off_x = -28 if x > cx_mid else 10
        off_y = 18  if y > cy_mid else -10
        tx, ty = x + off_x, y + off_y

        # shadow then foreground text
        cv2.putText(frame, lbl, (tx + 1, ty + 1), font, 0.42, (0, 0, 0),      2, cv2.LINE_AA)
        cv2.putText(frame, lbl, (tx,     ty),      font, 0.42, (0, 200, 255),  1, cv2.LINE_AA)

    # ── piece dots ────────────────────────────────────────────────────────────
    radius     = max(6, sq_px // 10)
    font_scale = max(0.28, radius / 20.0)

    for det in detections:
        if det['confidence'] < min_conf:
            continue

        cls = det['class_name']
        ax  = float(det['cx'])
        ay  = float(det['cy']) + float(det['h']) / 2 - float(det['w']) / 3

        if not _point_in_quad(ax, ay, quad):
            continue

        ix, iy = int(ax), int(ay)
        is_white = cls.isupper()

        fill   = (240, 240, 240) if is_white else (25,  25,  25)
        border = (30,  30,  30)  if is_white else (220, 220, 220)
        ink    = (20,  20,  20)  if is_white else (230, 230, 230)

        cv2.circle(frame, (ix, iy), radius,     fill,   -1, cv2.LINE_AA)
        cv2.circle(frame, (ix, iy), radius,     border,  1, cv2.LINE_AA)

        letter = _PIECE_LETTER.get(cls, '?')
        (tw, th), _ = cv2.getTextSize(letter, font, font_scale, 1)
        cv2.putText(frame, letter,
                    (ix - tw // 2, iy + th // 2),
                    font, font_scale, ink, 1, cv2.LINE_AA)

    return frame
