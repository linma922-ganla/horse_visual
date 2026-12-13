import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from horse_pose.cli import main
from horse_pose.inference import Mapping, decode, prepare


class PoseTests(unittest.TestCase):
    def test_preprocess_and_restore(self):
        frame = np.full((100, 200, 3), (10, 20, 30), dtype=np.uint8)
        tensor, mapping = prepare(frame, (320, 320))
        self.assertEqual(tensor.shape, (1, 3, 320, 320))
        self.assertEqual(tensor.dtype, np.float32)
        np.testing.assert_allclose(tensor[0, :, 160, 160], np.array([30, 20, 10]) / 255)
        points = np.array([[0., 80.], [320., 240.]])
        mapping.restore(points)
        np.testing.assert_array_equal(points, [[0, 0], [199, 99]])

    def test_raw_output_suppresses_overlapping_boxes(self):
        # Two overlapping boxes, one separate box. The higher score survives.
        raw = np.zeros((1, 29, 3), dtype=np.float32)
        raw[0, :5, :] = np.array([[25, 25, 80], [25, 25, 80], [20, 20, 20],
                                  [20, 20, 20], [0.9, 0.8, 0.7]])
        raw[0, 5:, :] = np.repeat([[25], [30], [0.9]], 8, axis=1).T.reshape(24, 1)
        results = decode(raw, Mapping(100, 100, 1, 1, 0, 0))
        self.assertEqual(len(results), 2)
        np.testing.assert_allclose(results[0].box, [15, 15, 35, 35])
        self.assertEqual(results[0].keypoints.shape, (8, 3))

    def test_postprocessed_output_filters_by_score_and_class(self):
        output = np.zeros((1, 3, 30), dtype=np.float32)
        output[0, :, :6] = [[0, 0, 40, 40, .91, 0], [0, 0, 40, 40, .1, 0], [0, 0, 40, 40, .99, 1]]
        map_ = Mapping(100, 100, 1, 1, 0, 0)
        self.assertEqual(len(decode(output, map_)), 1)
        self.assertEqual(decode(output, map_, confidence=1.0), [])

    def test_unsupported_layout_fails(self):
        with self.assertRaisesRegex(ValueError, "Unsupported pose output"):
            decode(np.zeros((1, 56, 8400)), Mapping(10, 10, 1, 1, 0, 0))

    def test_synthetic_cli_writes_image(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "preview.png"
            self.assertEqual(main(["--example", "--output", str(output)]), 0)
            frame = cv2.imdecode(np.fromfile(output, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(frame.shape, (420, 720, 3))


if __name__ == "__main__":
    unittest.main()
