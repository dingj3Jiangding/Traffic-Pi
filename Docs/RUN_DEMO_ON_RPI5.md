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

### 3.2 Full explicit args
```bash
python main.py \
  --source 0 \
  --model yolov8n.pt \
  --conf 0.25 \
  --imgsz 640 \
  --show-fps true \
  --print-interval 1
```

### 3.3 Use a video file
```bash
python main.py --source ./data/test.mp4
```

## 4. CLI Arguments
- `--source`: camera index or video path, default `0`
- `--model`: model path, default `yolov8n.pt`
- `--conf`: confidence threshold, default `0.25`
- `--imgsz`: inference image size, default `640`
- `--show-fps`: draw FPS (`true/false`), default `true`
- `--print-interval`: terminal print interval in seconds, default `1.0`
- `--max-read-fails`: max consecutive frame read failures before exit, default `30`

## 5. Runtime Behavior
- Counted classes only: `car`, `bus`, `truck`, `motorcycle`, `bicycle`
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

## 7. Demo Acceptance Checklist
- `python main.py` starts the app.
- Camera stream opens and detections are shown.
- Terminal prints traffic stats.
- App runs for 5 minutes without crash.
