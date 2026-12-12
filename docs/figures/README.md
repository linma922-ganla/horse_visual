# 图表与演示输出

- [处理流程图](inference-pipeline.png)展示从本地画面、缩放补边到坐标还原和绘制的步骤。
- [八点骨架示意](horse-keypoints.png)标出模型要求的点序和连线。
- [场景数量图](public-sample-counts.png)统计这四张公开样图，不涉及训练或模型准确率。
- [站立样图推理输出](standing-inference.jpg)使用兼容 ONNX 模型在本机运行生成。图像底图为 [Horse in a pen](https://commons.wikimedia.org/wiki/File:Horse_in_a_pen.jpg)，署名 Jojovavasasa，[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。处理包括缩放、移除元数据和叠加预测框及骨架。图中是模型预测。
