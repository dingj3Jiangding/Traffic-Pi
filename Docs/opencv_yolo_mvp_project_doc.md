# OpenCV + YOLO 最小可运行 Demo（MVP）项目说明

## 1. 项目目标（Objective）

本项目的目标是构建一个**最小可运行的计算机视觉检测系统（MVP）**，实现以下功能：

- 使用 **YOLO（You Only Look Once）模型**进行目标检测
- 使用 **OpenCV**进行视频流读取与可视化
- 支持：
  - 图片输入
  - 视频输入（本地视频 / 摄像头）
- 输出带检测框（bounding box）的可视化结果

核心目标是：**在最短时间内跑通完整 pipeline，而不是追求精度或复杂系统设计。**

---

## 2. 技术栈（Tech Stack）

必须使用：

- Python 3.8+
- OpenCV (`cv2`)
- YOLO（推荐以下之一）：
  - `ultralytics` YOLOv8（推荐，最简单）
  - 或 YOLOv5（次选）

推荐安装方式：

```bash
pip install opencv-python ultralytics
```

---

## 3. MVP 功能范围（Scope）

### 3.1 必须实现的输入

支持以下任意一种：

- 图片（`.jpg` / `.png`）
- 视频文件（`.mp4`）
- 摄像头（`cv2.VideoCapture(0)`）

### 3.2 推理（Inference）

- 使用预训练 YOLO 模型，无需自行训练
- 至少支持 COCO 默认类别检测

### 3.3 输出

- 在图像上绘制：
  - bounding box
  - class label
  - confidence score
- 使用 OpenCV 显示结果窗口

### 3.4 实时性（可选但推荐）

- 视频流处理达到可演示水平即可
- 现阶段不强制优化 FPS

---

## 4. 非目标（Out of Scope）

当前阶段**不考虑**：

- 模型训练 / fine-tuning
- 多模型融合
- tracking（如 DeepSORT）
- 边缘部署（FPGA / TensorRT）
- 高性能优化
- ROS 集成

这些内容都应留到后续版本。

---

## 5. 系统最小架构（Minimal Pipeline）

```text
Input (image / video / camera)
        ↓
OpenCV读取
        ↓
YOLO模型推理
        ↓
解析检测结果
        ↓
OpenCV绘制bounding box
        ↓
显示 / 输出
```

这个 pipeline 的重点是：**先验证输入、推理、可视化这三段链路都能打通。**

---

## 6. 推荐实现方案（Implementation Strategy）

### 推荐：使用 `ultralytics YOLOv8`

原因：

- API 极简
- 不需要手写后处理（例如 NMS）
- 上手最快
- 最适合先做一个能跑的 demo

推荐模型：

- `yolov8n.pt`

理由：

- 模型小
- 下载方便
- 推理速度快
- 足够用于 MVP 演示

---

## 7. 推荐代码结构（Expected Code Structure）

```text
project/
│
├── main.py          # 主程序入口
├── detector.py      # YOLO封装（可选）
├── utils.py         # 可选工具函数
└── README.md
```

对于 MVP，实际上只写一个 `main.py` 也可以接受。

原则：**不要过度设计。**

---

## 8. 参考实现（Minimal Example）

### 8.1 图片检测最小版本

```python
from ultralytics import YOLO
import cv2

# 加载模型
model = YOLO("yolov8n.pt")

# 读取图片
img = cv2.imread("test.jpg")

# 推理
results = model(img)

# 绘制结果
annotated_frame = results[0].plot()

# 显示
cv2.imshow("Result", annotated_frame)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

### 8.2 视频 / 摄像头检测最小版本

```python
from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)  # 摄像头

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    annotated = results[0].plot()

    cv2.imshow("YOLO Demo", annotated)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC退出
        break

cap.release()
cv2.destroyAllWindows()
```

---

## 9. 输入输出约定（I/O Contract）

### 输入

OpenCV 读入后的图像帧：

```python
frame: np.ndarray  # shape = (H, W, 3), BGR格式
```

### 输出

YOLO 结果中重点关注：

```python
results[0].boxes
```

常用字段包括：

- `xyxy`：检测框坐标
- `cls`：类别 id
- `conf`：置信度

如果只需要可视化，直接使用：

```python
results[0].plot()
```

即可得到画好框的图像。

---

## 10. 成功标准（Success Criteria）

当满足以下条件时，可以认为 MVP 完成：

- 脚本可以直接运行，无明显报错
- 能打开图片、视频或摄像头
- 能检测到常见目标（如 person、car）
- 能在窗口中显示检测框和类别信息

换句话说：**“能跑起来并看见结果” 就算成功。**

---

## 11. 后续扩展方向（Next Steps）

在 MVP 跑通后，可以继续扩展为：

### 11.1 功能扩展

- 只检测某些指定类别
- 保存检测后的视频 / 图片
- 显示 FPS
- 加入键盘控制（暂停、退出、截图）

### 11.2 算法扩展

- 目标跟踪（tracking）
- 实例分割
- 姿态估计
- 多模型联合感知

### 11.3 系统扩展

- ROS 集成
- Raspberry Pi / Jetson 部署
- ONNX / TensorRT 加速
- FPGA 加速视觉推理链路

---

## 12. 给接手模型的明确指令（Important Instructions for Another Model）

如果你是接手这个项目的模型，请严格遵循以下要求：

1. **不要重新设计复杂架构。**
2. **优先保证代码可运行。**
3. 使用 `ultralytics YOLOv8`。
4. 输出一个可以直接运行的 `main.py`。
5. 默认先支持摄像头输入；如果摄像头不可用，再支持图片输入。
6. 不要加入训练、数据集处理、模型转换等无关内容。
7. 第一目标是做出一个可以演示的最小 demo。

---

## 13. 一句话总结（Project Essence）

这是一个**“打通 OpenCV 读取 + YOLO 检测 + 可视化输出” 的最小视觉 demo 项目**，目标是快速验证完整感知链路，而不是做算法研究或系统优化。

