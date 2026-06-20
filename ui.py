"""
ui.py — Floating dark-theme HUD drawn with OpenCV primitives.

Draws:
  • Semi-transparent control panel (sliders shown as text + bar)
  • FPS counter
  • Hand-count indicator
  • Vortex ring animations around whirlpool centres
  • Keyboard shortcut legend

All drawing is done on a separate BGRA overlay that is alpha-composited
onto the BGR frame, so the video behind the panel stays visible.
"""

from __future__ import annotations

import cv2
import numpy as np

from effects import draw_vortex_rings


# ──────────────────────────────────────────────────────────────────
# Colour palette (BGR)
# ──────────────────────────────────────────────────────────────────
C_BG = (20, 20, 30)          # panel background
C_ACCENT = (180, 120, 60)    # slider fill (warm orange)
C_TEXT = (220, 220, 230)     # primary text
C_DIM = (120, 120, 130)      # secondary / dimmed text
C_GREEN = (60, 220, 100)
C_RED = (60, 80, 220)
C_CYAN = (220, 200, 60)


def _alpha_overlay(
    base: np.ndarray,
    overlay_bgr: np.ndarray,
    alpha: float,
    x: int,
    y: int,
    w: int,
    h: int,
) -> None:
    """Blend a BGR patch onto *base* in-place with uniform alpha."""
    roi = base[y : y + h, x : x + w]
    cv2.addWeighted(overlay_bgr, alpha, roi, 1 - alpha, 0, roi)


def _bar(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    value: float,
    vmin: float,
    vmax: float,
    color: tuple = C_ACCENT,
) -> None:
    """Draw a filled progress bar."""
    ratio = np.clip((value - vmin) / max(vmax - vmin, 1e-6), 0, 1)
    filled = int(w * ratio)
    cv2.rectangle(frame, (x, y), (x + w, y + 6), C_DIM, -1)
    if filled > 0:
        cv2.rectangle(frame, (x, y), (x + filled, y + 6), color, -1)


def draw_ui(
    frame: np.ndarray,
    params: dict,
    fps: float,
    hand_count: int,
    whirlpools: list[dict],
    tick: int,
    effect_enabled: bool,
    tracking_enabled: bool,
) -> np.ndarray:
    """
    Composite the full HUD onto *frame* and return the result.

    Parameters
    ----------
    frame           : BGR frame (will be modified in-place via overlay)
    params          : current parameter dict (see main.py for keys)
    fps             : measured frames per second
    hand_count      : number of detected hands this frame
    whirlpools      : list of active whirlpool descriptors for ring anim
    tick            : monotonic frame counter (drives animations)
    effect_enabled  : whether the swirl effect is on
    tracking_enabled: whether hand tracking is on
    """
    h, w = frame.shape[:2]

    # ── Vortex ring animation ─────────────────────────────────────
    for wp in whirlpools:
        ring_color = (120, 220, 255) if wp.get("rotation_sign", 1) > 0 else (255, 180, 80)
        draw_vortex_rings(
            frame,
            wp["cx"],
            wp["cy"],
            wp["radius"],
            wp["strength"],
            tick,
            color=ring_color,
        )

    # ── Control panel ─────────────────────────────────────────────
    PANEL_W = 280
    PANEL_H = 340
    PANEL_X = 12
    PANEL_Y = 12
    MARGIN = 10
    LINE_H = 32

    # Draw translucent background
    panel_patch = np.full((PANEL_H, PANEL_W, 3), C_BG, dtype=np.uint8)
    _alpha_overlay(frame, panel_patch, 0.72, PANEL_X, PANEL_Y, PANEL_W, PANEL_H)

    # Border
    cv2.rectangle(
        frame,
        (PANEL_X, PANEL_Y),
        (PANEL_X + PANEL_W, PANEL_Y + PANEL_H),
        C_ACCENT,
        1,
    )

    # Title bar
    cv2.rectangle(
        frame,
        (PANEL_X, PANEL_Y),
        (PANEL_X + PANEL_W, PANEL_Y + 28),
        C_ACCENT,
        -1,
    )
    cv2.putText(
        frame,
        "  Whirlpool Camera",
        (PANEL_X + 4, PANEL_Y + 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (10, 10, 20),
        1,
        cv2.LINE_AA,
    )

    # Parameter sliders (text + bar)
    slider_defs = [
        ("Strength", "strength", 0.0, 5.0),
        ("Radius",   "radius",   20.0, 400.0),
        ("Decay",    "decay",    0.1,  5.0),
        ("Rotation", "rot_speed", 0.01, 3.0),
        ("Smoothness","smoothness", 1, 20),
        ("Blur",     "blur",     0, 15),
        ("FPS Limit","fps_limit", 10, 60),
    ]

    ty = PANEL_Y + 36
    for label, key, vmin, vmax in slider_defs:
        val = params.get(key, 0)
        cv2.putText(
            frame,
            f"{label}:",
            (PANEL_X + MARGIN, ty + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            C_TEXT,
            1,
            cv2.LINE_AA,
        )
        val_str = f"{val:.1f}" if isinstance(val, float) else str(val)
        cv2.putText(
            frame,
            val_str,
            (PANEL_X + PANEL_W - 45, ty + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            C_CYAN,
            1,
            cv2.LINE_AA,
        )
        _bar(frame, PANEL_X + MARGIN, ty + 17, PANEL_W - MARGIN * 2 - 6, val, vmin, vmax)
        ty += LINE_H

    # ── Status row ────────────────────────────────────────────────
    STATUS_Y = PANEL_Y + PANEL_H + 8
    STATUS_H = 28

    status_patch = np.full((STATUS_H, PANEL_W, 3), C_BG, dtype=np.uint8)
    _alpha_overlay(frame, status_patch, 0.72, PANEL_X, STATUS_Y, PANEL_W, STATUS_H)
    cv2.rectangle(frame, (PANEL_X, STATUS_Y), (PANEL_X + PANEL_W, STATUS_Y + STATUS_H), C_ACCENT, 1)

    eff_col = C_GREEN if effect_enabled else C_RED
    trk_col = C_GREEN if tracking_enabled else C_RED
    cv2.putText(frame, f"FPS:{fps:5.1f}", (PANEL_X + 6, STATUS_Y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_CYAN, 1, cv2.LINE_AA)
    cv2.putText(frame, f"Hands:{hand_count}", (PANEL_X + 90, STATUS_Y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_TEXT, 1, cv2.LINE_AA)
    cv2.putText(frame, "FX", (PANEL_X + 175, STATUS_Y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, eff_col, 1, cv2.LINE_AA)
    cv2.putText(frame, "TRK", (PANEL_X + 218, STATUS_Y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, trk_col, 1, cv2.LINE_AA)

    # ── Keyboard legend ───────────────────────────────────────────
    LEG_Y = h - 90
    legend_lines = [
        "Q/W: Strength  E/R: Radius   T/Y: Decay",
        "U/I: Rotation  O/P: Smooth   [/]: Blur",
        "F: Toggle FX   H: Tracking   SPACE: Reset",
        "ESC / X: Quit",
    ]
    leg_patch = np.full((80, w, 3), C_BG, dtype=np.uint8)
    _alpha_overlay(frame, leg_patch, 0.60, 0, LEG_Y, w, 80)
    for i, line in enumerate(legend_lines):
        cv2.putText(
            frame, line,
            (10, LEG_Y + 16 + i * 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_DIM, 1, cv2.LINE_AA,
        )

    return frame


def update_parameters(params: dict, key_code: int) -> dict:
    """
    Map OpenCV key codes to parameter nudges.
    Returns the (possibly updated) params dict.
    """
    STEP = {
        "strength":  0.1,
        "radius":    10.0,
        "decay":     0.1,
        "rot_speed": 0.05,
        "smoothness": 1,
        "blur":       1,
        "fps_limit":  5,
    }
    LIMITS = {
        "strength":  (0.0, 5.0),
        "radius":    (20.0, 400.0),
        "decay":     (0.1, 5.0),
        "rot_speed": (0.01, 3.0),
        "smoothness": (1, 20),
        "blur":       (0, 15),
        "fps_limit":  (10, 60),
    }

    mapping = {
        ord("q"): ("strength",   +1),
        ord("w"): ("strength",   -1),
        ord("e"): ("radius",     +1),
        ord("r"): ("radius",     -1),
        ord("t"): ("decay",      +1),
        ord("y"): ("decay",      -1),
        ord("u"): ("rot_speed",  +1),
        ord("i"): ("rot_speed",  -1),
        ord("o"): ("smoothness", +1),
        ord("p"): ("smoothness", -1),
        ord("["): ("blur",       +1),
        ord("]"): ("blur",       -1),
        ord(";"): ("fps_limit",  +1),
        ord("'"): ("fps_limit",  -1),
    }

    if key_code in mapping:
        k, sign = mapping[key_code]
        lo, hi = LIMITS[k]
        params[k] = float(
            np.clip(params[k] + sign * STEP[k], lo, hi)
        )
        if k == "smoothness":
            params[k] = int(params[k])
        if k == "blur":
            params[k] = int(params[k])
        if k == "fps_limit":
            params[k] = int(params[k])

    return params
