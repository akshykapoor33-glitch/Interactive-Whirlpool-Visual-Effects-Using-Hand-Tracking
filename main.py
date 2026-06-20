"""
main.py — Whirlpool Camera (OpenCV desktop app)
================================================

Controls
--------
  Q / W   → Strength +/-
  E / R   → Radius +/-
  T / Y   → Decay +/-
  U / I   → Rotation Speed +/-
  O / P   → Smoothness +/-
  [ / ]   → Blur +/-
  ; / '   → FPS Limit +/-
  F       → Toggle swirl effect on/off
  H       → Toggle hand tracking on/off
  SPACE   → Reset all parameters to defaults
  ESC / X → Quit

Usage
-----
  python main.py [--camera 0] [--width 1280] [--height 720] [--flask]

  --camera  : webcam device index (default 0)
  --width   : capture width (default 1280)
  --height  : capture height (default 720)
  --flask   : also start a Flask MJPEG server on http://localhost:5000
"""

from __future__ import annotations

import argparse
import time
import threading
from collections import deque

import cv2
import numpy as np

from effects import apply_swirl_effect
from hand_tracking import HandTracker
from ui import draw_ui, update_parameters


# ──────────────────────────────────────────────────────────────────
# Default parameters
# ──────────────────────────────────────────────────────────────────
DEFAULT_PARAMS: dict = {
    "strength":   2.0,   # radians of peak twist
    "radius":     120.0, # characteristic radius in pixels
    "decay":      1.5,   # decay rate (higher → more local)
    "rot_speed":  0.5,   # rotation speed multiplier (future: animated twist)
    "smoothness": 7,     # moving-average window size
    "blur":       0,     # Gaussian blur kernel half-size (0 = off)
    "fps_limit":  30,    # max frames per second
}

# ──────────────────────────────────────────────────────────────────
# Optional Flask MJPEG server
# ──────────────────────────────────────────────────────────────────
_flask_frame: np.ndarray | None = None
_flask_lock = threading.Lock()


def _run_flask() -> None:
    """Serve a live MJPEG stream at http://localhost:5000/video_feed"""
    try:
        from flask import Flask, Response

        app = Flask(__name__)

        def _gen():
            global _flask_frame
            while True:
                time.sleep(0.033)
                with _flask_lock:
                    if _flask_frame is None:
                        continue
                    _, buf = cv2.imencode(".jpg", _flask_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                    + buf.tobytes()
                    + b"\r\n"
                )

        @app.route("/video_feed")
        def video_feed():
            return Response(_gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

        @app.route("/")
        def index():
            return (
                "<html><body style='background:#111;margin:0'>"
                "<img src='/video_feed' style='width:100%;height:100vh;object-fit:contain'>"
                "</body></html>"
            )

        app.run(host="0.0.0.0", port=5000, threaded=True)
    except ImportError:
        print("[WARNING] Flask not installed — browser streaming unavailable.")


# ──────────────────────────────────────────────────────────────────
# FPS measurement
# ──────────────────────────────────────────────────────────────────
class FPSCounter:
    def __init__(self, window: int = 30) -> None:
        self._times: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        self._times.append(time.perf_counter())
        if len(self._times) < 2:
            return 0.0
        return (len(self._times) - 1) / (self._times[-1] - self._times[0])


# ──────────────────────────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────────────────────────
def main(camera_idx: int = 0, cap_w: int = 1280, cap_h: int = 720, use_flask: bool = False) -> None:
    global _flask_frame

    # ── Camera setup ──────────────────────────────────────────────
    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam at index {camera_idx}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cap_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cap_h)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Camera {camera_idx} opened at {actual_w}×{actual_h}")

    # ── Optional Flask thread ─────────────────────────────────────
    if use_flask:
        flask_thread = threading.Thread(target=_run_flask, daemon=True)
        flask_thread.start()
        print("[INFO] Flask server started → http://localhost:5000")

    # ── Components ────────────────────────────────────────────────
    tracker = HandTracker(
        max_num_hands=2,
        detection_confidence=0.65,
        tracking_confidence=0.65,
        smoothness=DEFAULT_PARAMS["smoothness"],
    )

    params = dict(DEFAULT_PARAMS)  # mutable copy
    fps_counter = FPSCounter()
    effect_enabled = True
    tracking_enabled = True
    tick = 0

    cv2.namedWindow("Whirlpool Camera", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Whirlpool Camera", actual_w, actual_h)

    last_frame_time = time.perf_counter()

    # ── Capture loop ──────────────────────────────────────────────
    while True:
        # FPS limiter
        fps_limit = params["fps_limit"]
        now = time.perf_counter()
        elapsed = now - last_frame_time
        target_dt = 1.0 / fps_limit
        if elapsed < target_dt:
            time.sleep(target_dt - elapsed)
        last_frame_time = time.perf_counter()

        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Empty frame received — retrying…")
            time.sleep(0.05)
            continue

        # Mirror horizontally (selfie mode)
        frame = cv2.flip(frame, 1)

        tick += 1
        fps = fps_counter.tick()

        # ── Hand detection ────────────────────────────────────────
        tracker.enabled = tracking_enabled
        tracker.set_smoothness(int(params["smoothness"]))
        hands = detect_hands(tracker, frame)

        # ── Build whirlpool descriptors ───────────────────────────
        whirlpools = build_whirlpools(hands, params)

        # ── Apply swirl ───────────────────────────────────────────
        display = apply_swirl_effect(
            frame,
            whirlpools,
            blur_amount=int(params["blur"]),
            enabled=effect_enabled,
        )

        # ── Draw landmarks on top ─────────────────────────────────
        if tracking_enabled:
            tracker.draw_landmarks(display, hands)

        # ── HUD overlay ───────────────────────────────────────────
        display = draw_ui(
            display,
            params,
            fps,
            len(hands),
            whirlpools,
            tick,
            effect_enabled,
            tracking_enabled,
        )

        # ── Show ──────────────────────────────────────────────────
        cv2.imshow("Whirlpool Camera", display)

        # Flask frame share
        if use_flask:
            with _flask_lock:
                _flask_frame = display.copy()

        # ── Keyboard handling ─────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (27, ord("x")):          # ESC or X → quit
            break
        elif key == ord("f"):              # toggle effect
            effect_enabled = not effect_enabled
        elif key == ord("h"):              # toggle tracking
            tracking_enabled = not tracking_enabled
        elif key == ord(" "):              # reset params
            params = dict(DEFAULT_PARAMS)
            print("[INFO] Parameters reset to defaults.")
        else:
            params = update_parameters(params, key)

    # ── Cleanup ───────────────────────────────────────────────────
    cap.release()
    tracker.close()
    cv2.destroyAllWindows()
    print("[INFO] Whirlpool Camera closed.")


# ──────────────────────────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────────────────────────

def detect_hands(tracker: HandTracker, frame: np.ndarray):
    """Thin wrapper so the function name matches the spec."""
    return tracker.detect_hands(frame)


def smooth_landmarks(tracker: HandTracker, value: int) -> None:
    """Externally adjustable smoother window."""
    tracker.set_smoothness(value)


def build_whirlpools(hands, params: dict) -> list[dict]:
    """
    Convert detected HandInfo objects into whirlpool descriptors.

    Two-hand rule:
      - Right hand → counter-clockwise (+1)
      - Left hand  → clockwise (-1)
    Velocity is used to dynamically boost strength, making fast
    movements create stronger vortices.
    """
    whirlpools = []
    for hand in hands:
        velocity_boost = min(hand.velocity * 0.04, 2.0)
        sign = 1 if hand.label == "Right" else -1
        whirlpools.append({
            "cx": hand.palm_cx,
            "cy": hand.palm_cy,
            "strength": params["strength"] + velocity_boost,
            "radius":   params["radius"],
            "decay":    params["decay"],
            "rotation_sign": sign,
        })
    return whirlpools


# ──────────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Whirlpool Camera — hand-driven swirl effect")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--width",  type=int, default=1280, help="Capture width  (default: 1280)")
    parser.add_argument("--height", type=int, default=720,  help="Capture height (default: 720)")
    parser.add_argument("--flask",  action="store_true", help="Also stream via Flask on :5000")
    args = parser.parse_args()

    try:
        main(
            camera_idx=args.camera,
            cap_w=args.width,
            cap_h=args.height,
            use_flask=args.flask,
        )
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
