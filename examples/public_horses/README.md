# 马匹姿态公开样图

这组照片用于验证命令行能处理站立、奔跑和跳跃画面。该目录含站立 1 张、奔跑 1 张、跳跃 2 张。

照片来自 Wikimedia Commons。`scene` 是人工填写的场景描述，仓库未提供人工关键点坐标、模型训练划分或评测基准。真实推理需另行提供兼容的 ONNX 权重。示例：

```bash
horse-pose --model models/horse.onnx --source examples/public_horses/images/jump-a.jpg --output outputs/jump.jpg
```

## 来源和授权

照片均进行了方向校正、缩放、元数据移除和 JPEG 重编码。各照片继续沿用本表的授权。`manifest.csv` 记录来源、署名、授权链接、尺寸和 SHA-256 校验值。项目图表、代码和照片各自遵循其适用条款。

| 文件 | 拍摄者或署名 | 授权 | 原始文件 |
|---|---|---|---|
| `standing-a.jpg` | Jojovavasasa | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | [Horse in a pen](https://commons.wikimedia.org/wiki/File:Horse_in_a_pen.jpg) |
| `gallop-a.jpg` | Dori | [CC BY-SA 3.0 US](https://creativecommons.org/licenses/by-sa/3.0/us/) | [Horse galloping 5191](https://commons.wikimedia.org/wiki/File:Horse_galloping_5191.jpg) |
| `jump-a.jpg` | Kerri-Jo Stewart | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | [Darginka free jumping](https://commons.wikimedia.org/wiki/File:Darginka_free_jumping.jpg) |
| `jump-b.jpg` | catherine | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | [Jump4](https://commons.wikimedia.org/wiki/File:Jump4.jpg) |

![公开样图场景分布](../../docs/figures/public-sample-counts.png)
