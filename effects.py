"""
effects.py — Whirlpool/swirl pixel-warping effect.

Core idea:
  For every output pixel (x, y):
    1. Shift to hand-centred coords (dx, dy).
    2. Convert to polar (r, θ).
    3. Add an angle twist that decays exponentially with r.
    4. Convert back to cartesian → sample source frame there.
  Multiple whirlpools are composed by accumulating the displacement
  vectors and then doing a single remap, which avoids chaining
  artifacts and keeps performance high.
"""

import cv2
import numpy as np


# ──────────────────────────────────────────────────────────────────
# Pre-built pixel-coordinate grids (rebuilt lazily when frame size
# changes so we never allocate inside the hot path).
# ──────────────────────────────────────────────────────────────────
_grid_shape: tuple = (0, 0)
_grid_x: np.ndarray = None
_grid_y: np.ndarray = None


def _ensure_grids(h: int, w: int) -> None:
    global _grid_shape, _grid_x, _grid_y
    if _grid_shape != (h, w):
        _grid_y, _grid_x = np.mgrid[0:h, 0:w].astype(np.float32)
        _grid_shape = (h, w)


# ──────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────

def calculate_whirlpool(
    cx: float,
    cy: float,
    strength: float,
    radius: float,
    decay: float,
    rotation_sign: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (map_x, map_y) displacement arrays for one whirlpool centre.

    Parameters
    ----------
    cx, cy        : whirlpool centre in pixel coords
    strength      : peak angular twist in radians
    radius        : characteristic radius (pixels) — twist = strength at r=0
    decay         : controls how quickly twist falls off (higher = faster decay)
    rotation_sign : +1 counter-clockwise, -1 clockwise

    The twist at distance r is:
        θ_new = θ + strength * exp(−decay * r / radius)
    """
    h, w = _grid_shape

    dx = _grid_x - cx
    dy = _grid_y - cy

    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)

    # Exponential decay keeps the effect local and smooth
    twist = rotation_sign * strength * np.exp(-decay * r / radius)
    theta_new = theta + twist

    map_x = cx + r * np.cos(theta_new)
    map_y = cy + r * np.sin(theta_new)

    return map_x.astype(np.float32), map_y.astype(np.float32)


def apply_swirl_effect(
    frame: np.ndarray,
    whirlpools: list[dict],
    blur_amount: int = 0,
    enabled: bool = True,
) -> np.ndarray:
    """
    Warp *frame* using all whirlpool descriptors in the list.

    Each whirlpool dict must contain:
        cx, cy, strength, radius, decay, rotation_sign

    Overlapping whirlpools are blended by averaging their individual
    displacement vectors, weighted by the local twist magnitude.
    This avoids the double-sampling artefacts you'd get from chaining.

    Parameters
    ----------
    frame       : BGR source frame (already flipped / mirrored)
    whirlpools  : list of whirlpool parameter dicts
    blur_amount : if > 0, apply a Gaussian blur to the warped frame
    enabled     : when False, return the frame unmodified

    Returns
    -------
    Warped BGR frame (same shape as input).
    """
    if not enabled or not whirlpools:
        return frame

    h, w = frame.shape[:2]
    _ensure_grids(h, w)

    # Accumulate weighted displacements
    total_map_x = _grid_x.copy()
    total_map_y = _grid_y.copy()
    total_weight = np.zeros((h, w), dtype=np.float32)

    for wp in whirlpools:
        mx, my = calculate_whirlpool(
            cx=wp["cx"],
            cy=wp["cy"],
            strength=wp["strength"],
            radius=wp["radius"],
            decay=wp["decay"],
            rotation_sign=wp.get("rotation_sign", 1),
        )

        # Weight by the absolute displacement magnitude so stronger /
        # closer regions dominate in overlapping zones.
        weight = np.hypot(mx - _grid_x, my - _grid_y) + 1e-6

        total_map_x += weight * (mx - _grid_x)
        total_map_y += weight * (my - _grid_y)
        total_weight += weight

    # Normalise and produce final sampling maps
    safe_weight = np.maximum(total_weight, 1e-6)
    final_map_x = (_grid_x + total_map_x / safe_weight).clip(0, w - 1)
    final_map_y = (_grid_y + total_map_y / safe_weight).clip(0, h - 1)

    # Single remap call — fast C++ bilinear interpolation
    warped = cv2.remap(
        frame,
        final_map_x.astype(np.float32),
        final_map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,  # avoids black edges
    )

    if blur_amount > 0:
        k = blur_amount * 2 + 1  # must be odd
        warped = cv2.GaussianBlur(warped, (k, k), 0)

    return warped


def draw_vortex_rings(
    overlay: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    strength: float,
    tick: int,
    color: tuple = (120, 220, 255),
) -> None:
    """
    Draw animated concentric rings around a whirlpool centre.
    Called from ui.py to give visual feedback even when the effect is subtle.
    """
    num_rings = 4
    for i in range(num_rings):
        # Rings pulse outward over time
        phase = (tick * 3 + i * 25) % 100 / 100.0
        r = int(radius * (0.15 + 0.85 * phase) * min(1.0, strength / 1.5))
        alpha = int(180 * (1.0 - phase))
        if r < 2:
            continue
        cv2.circle(
            overlay,
            (int(cx), int(cy)),
            r,
            (*color, alpha),
            1,
            cv2.LINE_AA,
        )
