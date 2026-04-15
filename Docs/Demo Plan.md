## Raspberry Pi 5 道路流量检测 Demo（MVP）实施计划

### 1. Summary
- 目标：在 Raspberry Pi 5（8G）上交付一个可演示的实时道路流量检测 demo，使用 `OpenCV + ultralytics YOLOv8`。
- 你已确认的方向：`USB 摄像头实时流`、`检测+计数`、`完整分层结构`、`叠加画面+终端统计`。
- 流量定义锁定为：`当前画面在场车辆数`（非过线累计，不做 tracking）。

### 2. Implementation Changes
- 工程结构采用分层模块：输入层（摄像头采集）→ 检测层（YOLO 推理）→ 统计层（车辆计数）→ 可视化层（画框与面板）→ 应用入口层（参数与主循环）。
- 检测模型固定为 `yolov8n.pt`（COCO 预训练），只统计车辆相关类别：`car / bus / truck / motorcycle / bicycle`。
- 运行主流程：
  1. 初始化摄像头与模型  
  2. 每帧推理并筛选车辆类别  
  3. 计算当前帧各类别数量与总数  
  4. 叠加 `bbox + label + conf + FPS + 车辆统计面板`  
  5. OpenCV 窗口实时显示，并在终端周期打印统计
- CLI/配置接口（决策完成）：
  - `--source 0`（默认 USB 摄像头）
  - `--model yolov8n.pt`
  - `--conf 0.25`
  - `--imgsz 640`
  - `--show-fps true`
  - `--print-interval 1s`
- 异常处理要求：
  - 摄像头打不开时给出清晰错误并退出（非静默失败）
  - 帧读取失败连续超阈值后退出并提示
  - 模型加载失败时输出安装/权重提示

### 3. Public Interfaces / Types
- `Detector.infer(frame) -> detections`
  - 输入：`np.ndarray (H,W,3), BGR`
  - 输出：标准化检测列表（`bbox_xyxy, cls_name, conf`）
- `TrafficCounter.count(detections) -> count_summary`
  - 输出：`{total, by_class}`，定义为“当前帧在场数量”
- `Renderer.draw(frame, detections, count_summary, fps) -> annotated_frame`
  - 输出：可直接显示的叠加画面

### 4. Test Plan
- 环境验证：在 Pi 上完成依赖安装并成功加载 `yolov8n.pt`。
- 功能验证：
  1. 摄像头可打开并持续读取帧  
  2. 能识别常见车辆并正确画框  
  3. 终端统计数字与画面目标数量基本一致  
  4. FPS 可显示且主循环稳定运行（无明显卡死）
- 异常验证：
  1. 无摄像头时能报错退出  
  2. 模型文件缺失时报错信息可定位问题
- 验收标准（DoD）：
  - 一条命令可启动 demo
  - 现场可见“实时检测 + 车辆数量统计”
  - 连续运行 5 分钟无崩溃

### 5. Assumptions
- 使用官方预训练模型，不做训练/fine-tuning。
- 不做 tracking、过线计数、TensorRT/ONNX 优化（保持 MVP 范围）。
- 演示设备带显示输出（可使用 OpenCV 窗口）。
- 首版以“稳定可演示”为优先，后续再迭代真实交通流率指标。
