# 马匹姿态关键点检测

一个在本机运行的马匹姿态工具。输入图片、视频或摄像头画面，输出马匹检测框、八个解剖关键点和骨架连线。每帧独立推理，可绘制同一画面内的多匹马。

## 安装

推荐 Python 3.11 或 3.12。进入项目目录，在已激活的虚拟环境中安装。

```bash
python -m pip install -e .
```

## 快速试用

没有模型也能生成一张合成骨架预览。这一步只检验绘制，不代表识别效果。

```bash
horse-pose --example --output outputs/preview.png
```

真实推理请在本地提供兼容的马匹姿态 ONNX 文件。模型和输入素材由使用者自行提供，程序不会从网络下载模型，也不会上传输入或结果。

```bash
horse-pose --model models/horse.onnx --source inputs/horse.jpg --output outputs/pose.jpg
horse-pose --model models/horse.onnx --source inputs/horse.mp4 --output outputs/pose.mp4
horse-pose --model models/horse.onnx --camera 0 --show
```

摄像窗口用 Q 或 Esc 退出。不加 `--output` 时，摄像头与视频画面不会保存。无桌面环境可用输出文件代替窗口；摄像头离线检查可用 `--max-frames 12` 限制帧数。视频输出为带骨架的画面，不保留原音轨。

## 模型接口

- ONNX 输入为固定形状 `1×3×H×W`、float32，按 RGB 输入。
- 只支持一个 `horse` 类和八个点。点序为耳尖、口鼻、肩隆、臀端、前膝、前蹄尖、后飞节、后蹄尖。每点为 `(x, y, score)`。
- 原始输出为 `1×29×N`，依次为 `cx, cy, w, h, score` 和 24 个关键点值，程序负责 NMS。已抑制输出为 `1×N×30`（`N ≠ 29`），每行是 `x1, y1, x2, y2, score, class` 和 24 个关键点值。坐标均为模型输入像素。
- 默认框置信度 0.25，NMS IoU 0.70，关键点置信度 0.35。可通过 `--confidence`、`--iou`、`--point-confidence` 调整。程序只在两端的点均通过阈值时画连线。

已有兼容的 YOLO 姿态模型时，可在单独的本地导出环境用 Ultralytics 导出静态 ONNX。以 YOLO26 的原始输出为例：

```bash
yolo export model=horse-pose.pt format=onnx imgsz=640 dynamic=False simplify=False nms=False end2end=False
```

通用人体姿态模型的关键点布局不同。运行时采用 OpenCV、NumPy 和 ONNX Runtime，模型导出工具的安装及使用条款由相应上游项目提供。

## 自检

```bash
python -m unittest discover -s tests -v
```

自检使用程序生成的像素和坐标，无需真实图片或模型。项目用于关键点估计和可视化。遮挡、运动模糊或远距离小目标可能使点的位置不稳定。

## 参考

- [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html)
- [Ultralytics 模型导出](https://docs.ultralytics.com/modes/export/)

## 公开样图与图表

- [马匹姿态样图](examples/public_horses)包含四张可复用照片，覆盖站立、奔跑和跳跃。[许可与来源清单](examples/public_horses/manifest.csv)记录各图的作者、来源和许可。
- [图表](docs/figures)包含样图分布、推理流程、八个关键点的位置示意和一张本地推理结果。

![站立样图的本地关键点推理结果](docs/figures/standing-inference.jpg)
