"""Image preprocessing and decoding for single-class horse pose ONNX exports."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

POINT_COUNT = 8
EDGES = ((0, 1), (1, 2), (2, 3), (2, 4), (4, 5), (3, 6), (6, 7))


@dataclass(frozen=True)
class Mapping:
    width: int
    height: int
    scale_x: float
    scale_y: float
    pad_x: int
    pad_y: int

    def restore(self, points):
        """Map padded-input pixel coordinates back to the original frame."""
        points[..., 0] = np.clip((points[..., 0] - self.pad_x) / self.scale_x, 0, self.width - 1)
        points[..., 1] = np.clip((points[..., 1] - self.pad_y) / self.scale_y, 0, self.height - 1)


@dataclass(frozen=True)
class Detection:
    box: np.ndarray
    score: float
    keypoints: np.ndarray


def prepare(frame, image_size):
    """Convert BGR to a padded, normalized 1×3×H×W float32 tensor."""
    src_h, src_w = frame.shape[:2]
    dst_h, dst_w = image_size
    scale = min(dst_w / src_w, dst_h / src_h)
    resized_w = max(1, round(src_w * scale))
    resized_h = max(1, round(src_h * scale))
    left, top = (dst_w - resized_w) // 2, (dst_h - resized_h) // 2
    resized = cv2.resize(frame, (resized_w, resized_h))
    padded = cv2.copyMakeBorder(
        resized, top, dst_h - resized_h - top, left, dst_w - resized_w - left,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 255.0
    return tensor, Mapping(src_w, src_h, resized_w / src_w, resized_h / src_h, left, top)


def decode(output, mapping, confidence=0.25, iou=0.70):
    """Decode raw (1,29,N) or postprocessed (1,N,30) pose predictions."""
    if output.ndim != 3 or output.shape[0] != 1:
        raise ValueError(f"Expected a single-image rank-3 pose output, got {output.shape}.")
    if output.shape[-1] == 30 and output.shape[1] != 29:
        rows = output[0]
        rows = rows[(rows[:, 4] >= confidence) & (rows[:, 5] == 0)]
        boxes, scores, points = rows[:, :4].copy(), rows[:, 4], rows[:, 6:].copy()
    elif output.shape[1] == 29:
        rows = output[0].T
        rows = rows[(rows[:, 4] >= confidence) & (rows[:, 2] > 0) & (rows[:, 3] > 0)]
        if not len(rows):
            return []
        xywh = rows[:, :4].copy()
        xywh[:, :2] -= xywh[:, 2:] / 2
        ids = cv2.dnn.NMSBoxes(xywh.tolist(), rows[:, 4].tolist(), 0.0, iou)
        ids = np.asarray(ids, dtype=np.intp).ravel()
        boxes = xywh[ids]
        boxes[:, 2:] += boxes[:, :2]
        scores, points = rows[ids, 4], rows[ids, 5:].copy()
    else:
        raise ValueError(
            f"Unsupported pose output {output.shape}. Expected 1×29×N or 1×N×30 "
            "for one horse class and eight keypoints."
        )
    mapping.restore(boxes.reshape(-1, 2))
    points = points.reshape(-1, POINT_COUNT, 3)
    mapping.restore(points[..., :2])
    return [Detection(b, float(s), p) for b, s, p in zip(boxes, scores, points)]


class PoseModel:
    def __init__(self, path: Path):
        import onnxruntime as ort

        try:
            self.session = ort.InferenceSession(path.read_bytes(), providers=["CPUExecutionProvider"])
        except Exception as error:
            raise ValueError("Could not open the ONNX model. Supply a compatible local pose export.") from error
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected one image input and one pose output.")
        node = inputs[0]
        shape = node.shape
        if (node.type != "tensor(float)" or len(shape) != 4 or list(shape[:2]) != [1, 3]
                or not all(isinstance(x, int) and x > 0 for x in shape[2:])):
            raise ValueError("Export the model with static 1×3×H×W float32 input.")
        self.input_name = node.name
        self.image_size = (shape[2], shape[3])

    def predict(self, frame, confidence, iou):
        tensor, mapping = prepare(frame, self.image_size)
        output, = self.session.run(None, {self.input_name: tensor})
        return decode(output, mapping, confidence, iou)
