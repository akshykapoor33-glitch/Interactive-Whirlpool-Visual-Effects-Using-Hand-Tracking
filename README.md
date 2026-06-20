# 🌀 Whirlpool Camera

A real-time webcam application that turns your hands into swirling whirlpool vortices using MediaPipe hand tracking and OpenCV pixel-warping mathematics.

---

## ✨ Features

| Feature | Detail |
|---|---|
| Hand tracking | MediaPipe — up to 2 hands, 21 landmarks each |
| Whirlpool math | Polar-coordinate angular twist with exponential decay |
| Multi-vortex | Both hands active simultaneously, blended naturally |
| Velocity boost | Fast hand movements automatically amplify the effect |
| Chirality | Right hand = CCW swirl, Left hand = CW swirl |
| HUD | Live FPS, parameter bars, keyboard legend |
| Ring animation | Animated vortex rings visualise each whirlpool |
| Flask stream | Optional MJPEG server for browser viewing |

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run

```bash
python main.py
```

### Options

```
python main.py --camera 0       # default webcam
python main.py --camera 1       # external webcam
python main.py --width 1920 --height 1080
python main.py --flask          # also serve at http://localhost:5000
```

---

## ⌨️ Keyboard Controls

| Key | Action |
|---|---|
| **Q / W** | Distortion strength +/- |
| **E / R** | Whirlpool radius +/- |
| **T / Y** | Decay rate +/- |
| **U / I** | Rotation speed +/- |
| **O / P** | Landmark smoothness +/- |
| **[ / ]** | Blur amount +/- |
| **; / '** | FPS limit +/- |
| **F** | Toggle swirl effect on/off |
| **H** | Toggle hand tracking on/off |
| **SPACE** | Reset all parameters to defaults |
| **ESC / X** | Quit |

---

## 🧮 The Math

Each whirlpool is a polar-coordinate angular warp:

```
For every output pixel (x, y):
  dx = x - cx,  dy = y - cy          # centre-relative coords
  r  = sqrt(dx² + dy²)               # radius
  θ  = atan2(dy, dx)                 # angle
  Δθ = sign × strength × exp(−decay × r / R)   # twist (decays with distance)
  θ' = θ + Δθ                        # new angle
  src_x = cx + r·cos(θ')            # source pixel to sample
  src_y = cy + r·sin(θ')
```

All arithmetic is vectorised with NumPy; a single `cv2.remap()` call
handles bilinear interpolation for the entire frame.

Multiple whirlpools are composed by accumulating *weighted* displacement
vectors (weight = local displacement magnitude) before the single remap,
which avoids chaining artefacts.

---

## 📁 Project Structure

```
whirlpool_camera/
├── main.py           # Entry point, main loop, CLI
├── effects.py        # Whirlpool math & image warping
├── hand_tracking.py  # MediaPipe wrapper + landmark smoothing
├── ui.py             # OpenCV HUD overlay + keyboard parameter mapping
├── requirements.txt
└── README.md
```

---

## 🔧 Performance Tips

- Lower `--width` / `--height` if CPU is the bottleneck (e.g. `--width 640 --height 480`).
- Increase **Decay** to keep the effect more local (faster).
- Reduce **Smoothness** to 3–4 if you want snappier tracking response.
- The NumPy grid is rebuilt only when the frame size changes, so it stays cached across frames.

---

## 📦 Requirements

```
opencv-python >= 4.8.0
mediapipe     >= 0.10.0
numpy         >= 1.24.0
flask         >= 3.0.0   # optional, only needed for --flask
```

Python 3.10+ recommended.
