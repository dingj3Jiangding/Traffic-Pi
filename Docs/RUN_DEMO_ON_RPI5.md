# Raspberry Pi 5 Setup and Run Guide

## 1. Goal
- Run a real-time road traffic detection MVP on Raspberry Pi 5 (8G).
- Stack: `OpenCV + YOLOv8 (ultralytics)`.
- Default input: USB camera (`--source 0`).
- Output:
  - On-screen overlay (`bbox + class + confidence + FPS + count panel`)
  - Periodic terminal stats (current in-frame vehicle counts)

## 2. Environment Setup

### 2.1 Recommended OS and Python
- Raspberry Pi OS Bookworm 64-bit
- Python 3.9+ (3.8+ should also work)

### 2.2 Create virtual environment
```bash
cd ~/uiuc_senior_project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2.3 Install dependencies
```bash
pip install -r requirements.txt
```

If `opencv-python` fails to install on Pi:
```bash
pip install opencv-python-headless ultralytics
```
Note: `opencv-python-headless` does not support `cv2.imshow`, so use it only for no-display environments.

## 3. How to Run

### 3.1 Default run (USB camera index 0)
```bash
python main.py
```

### 3.2 Raspberry Pi CSI camera (recommended on RPi5)
```bash
python main.py --source 0 --camera-backend auto
```

If running from SSH or without desktop display:
```bash
python main.py --source 0 --camera-backend auto --display false
```

### 3.3 Full explicit args
```bash
python main.py \
  --source 0 \
  --camera-backend auto \
  --model yolov8n.pt \
  --conf 0.25 \
  --imgsz 640 \
  --display false \
  --show-fps true \
  --show-congestion false \
  --print-interval 1
```

### 3.4 Use a video file
```bash
python main.py --source ./data/test.mp4
```

### 3.5 Enable congestion visualization
```bash
python main.py --source 0 --show-congestion true
```

The MVP congestion level is based on the number of vehicles in the current frame:
- `LOW`: fewer than 3 vehicles
- `MEDIUM`: 3 to 5 vehicles
- `HIGH`: 6 or more vehicles

## 4. CLI Arguments
- `--source`: camera index or video path, default `0`
- `--camera-backend`: `auto|opencv|picamera2`, default `auto`
- `--model`: model path, default `yolov8n.pt`
- `--conf`: confidence threshold, default `0.25`
- `--imgsz`: inference image size, default `640`
- `--display`: open OpenCV window (`true/false`), default `true`
- `--show-fps`: draw FPS (`true/false`), default `true`
- `--show-congestion`: draw congestion level bar and vehicle-area overlay (`true/false`), default `false`
- `--congestion-medium`: vehicle count threshold for medium congestion, default `3`
- `--congestion-high`: vehicle count threshold for high congestion, default `6`
- `--print-interval`: terminal print interval in seconds, default `1.0`
- `--max-read-fails`: max consecutive frame read failures before exit, default `30`

## 5. Runtime Behavior
- Counted classes only: `car`, `bus`, `truck`, `motorcycle`, `bicycle`
- Optional congestion visualization:
  - level bar in the stats panel
  - red overlay on vehicle areas for medium/high congestion
- Print format every `print-interval` seconds:
  - total vehicles in current frame
  - count per class
  - current FPS
- Press `ESC` or `q` to exit

## 6. Troubleshooting

### 6.1 Camera cannot open
Error example: `Failed to open source '0'`

Checks:
1. Verify USB camera connection and power.
2. Run `ls /dev/video*` and confirm device exists.
3. Try another index: `--source 1`.

For CSI cameras on Raspberry Pi 5:
1. Verify camera is detected: `rpicam-hello --list-cameras`.
2. Prefer backend auto/picamera2: `--camera-backend auto`.
3. If running in SSH, disable display with `--display false`.

### 6.2 Model load failure
Error example: `Failed to load model 'yolov8n.pt'`

Checks:
1. Ensure network access for first-time model download.
2. Manually place model file and pass `--model /path/to/model.pt`.
3. Verify package:
```bash
python -c "from ultralytics import YOLO; print('ok')"
```

### 6.3 No display window
Checks:
1. Run under desktop session (not pure SSH terminal without X forwarding).
2. Ensure `opencv-python` is installed (not only `opencv-python-headless`).
3. For headless operation, set `--display false`.

## 7. Demo Acceptance Checklist
- `python main.py` starts the app.
- Camera stream opens and detections are shown.
- Terminal prints traffic stats.
- App runs for 5 minutes without crash.
