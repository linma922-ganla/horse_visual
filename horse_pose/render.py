"""Draw predictions and an original synthetic preview."""
import cv2
import numpy as np

from .inference import Detection, EDGES


def annotate(frame, detections, point_confidence):
    canvas = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = np.rint(detection.box).astype(int)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (122, 226, 151), 2)
        cv2.putText(canvas, f"horse {detection.score:.2f}", (x1 + 4, max(20, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (122, 226, 151), 2, cv2.LINE_AA)
        points = np.rint(detection.keypoints[:, :2]).astype(int)
        visible = detection.keypoints[:, 2] >= point_confidence
        for first, second in EDGES:
            if visible[first] and visible[second]:
                cv2.line(canvas, tuple(points[first]), tuple(points[second]), (102, 193, 255), 3, cv2.LINE_AA)
        for number, (point, show) in enumerate(zip(points, visible), 1):
            if show:
                cv2.circle(canvas, tuple(point), 5, (255, 252, 239), -1, cv2.LINE_AA)
                cv2.putText(canvas, str(number), tuple(point + (7, -7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 252, 239), 1, cv2.LINE_AA)
    return canvas


def example():
    """Return a schematic with fabricated coordinates, without external assets."""
    frame = np.full((420, 720, 3), (32, 37, 30), dtype=np.uint8)
    cv2.putText(frame, "HORSE POSE / SYNTHETIC PREVIEW", (26, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (206, 228, 216), 1, cv2.LINE_AA)
    body = np.array([[150, 146], [167, 115], [200, 127], [228, 180], [454, 182],
                     [497, 207], [482, 251], [465, 281], [448, 266], [248, 270], [211, 220], [143, 198]])
    cv2.fillPoly(frame, [body], (62, 84, 63), cv2.LINE_AA)
    keypoints = np.array([[169, 120], [146, 190], [227, 199], [475, 205],
                         [221, 290], [191, 349], [472, 291], [507, 344]], dtype=np.float32)
    scores = np.full((8, 1), 0.99, dtype=np.float32)
    detection = Detection(np.array([111, 92, 538, 374]), 0.99, np.hstack((keypoints, scores)))
    return annotate(frame, [detection], 0.35)
