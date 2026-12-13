"""Command-line entry point for local inference."""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from .inference import PoseModel
from .render import annotate, example

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
WINDOW = "Horse Pose  |  Q or Esc to exit"


def save_image(output, frame):
    output.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(output.suffix.lower(), frame)
    if not ok:
        raise ValueError("Could not encode the image.")
    buffer.tofile(output)


def show(frame, delay):
    cv2.imshow(WINDOW, frame)
    key = cv2.waitKey(delay) & 0xFF
    return key not in (27, ord("q")) and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1


def process_image(args, transform):
    frame = cv2.imdecode(np.fromfile(args.source, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("OpenCV could not decode the input image.")
    picture, count = transform(frame)
    if args.output:
        save_image(args.output, picture)
    if args.show:
        show(picture, 0)
    print(f"1 image processed, {count} horse detections")


def process_stream(args, transform):
    source = args.camera if args.camera is not None else str(args.source)
    capture = cv2.VideoCapture(source)
    writer = None
    frames, detections = 0, 0
    try:
        if not capture.isOpened():
            raise ValueError("Could not open the input video or camera.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if math.isfinite(fps) and fps > 0 else 25.0
        while args.max_frames is None or frames < args.max_frames:
            ok, frame = capture.read()
            if not ok:
                if args.camera is not None:
                    raise ValueError("The camera stopped delivering frames.")
                break
            picture, count = transform(frame)
            frames += 1
            detections += count
            if args.output:
                if writer is None:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    size = (picture.shape[1], picture.shape[0])
                    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                    if not writer.isOpened():
                        raise ValueError("OpenCV could not create the MP4 output.")
                writer.write(picture)
            if args.show and not show(picture, 1):
                break
        if not frames:
            raise ValueError("No frames were decoded.")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    print(f"{frames} frames processed, {detections} horse detections across frames")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run horse keypoint inference locally.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path, help="local image or video")
    source.add_argument("--camera", type=int, help="webcam device index")
    source.add_argument("--example", action="store_true", help="synthetic preview without model weights")
    parser.add_argument("--model", type=Path, help="local ONNX horse keypoint model")
    parser.add_argument("--output", type=Path, help="optional annotated image or MP4")
    parser.add_argument("--show", action="store_true", help="open a local preview window")
    parser.add_argument("--max-frames", type=int, help="stop after this many video or camera frames")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--point-confidence", type=float, default=0.35)
    args = parser.parse_args(argv)
    if not args.example and args.model is None:
        parser.error("--model is required for image, video, and camera inference")
    if args.camera is not None and (args.camera < 0 or (not args.show and args.max_frames is None)):
        parser.error("use a nonnegative camera index and specify --show or --max-frames")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if not all(0 <= t <= 1 for t in (args.confidence, args.iou, args.point_confidence)):
        parser.error("thresholds must be between 0 and 1")
    args.is_image = bool(args.example or (args.source and args.source.suffix.lower() in IMAGE_TYPES))
    if args.output and args.output.suffix.lower() not in (IMAGE_TYPES if args.is_image else {".mp4"}):
        parser.error("use an image extension for stills, or .mp4 for video and camera")
    if args.source and args.output and args.source.resolve() == args.output.resolve():
        parser.error("input and output must be different files")
    if args.example and not (args.show or args.output):
        parser.error("--example requires --show or --output")
    return parser, args


def main(argv=None):
    parser, args = parse_args(argv)
    try:
        if args.example:
            frame = example()
            if args.output:
                save_image(args.output, frame)
            if args.show:
                show(frame, 0)
            print("Synthetic preview generated")
            return 0

        model = PoseModel(args.model)

        def transform(frame):
            items = model.predict(frame, args.confidence, args.iou)
            return annotate(frame, items, args.point_confidence), len(items)

        if args.is_image:
            process_image(args, transform)
        else:
            process_stream(args, transform)
    except (cv2.error, OSError, ValueError, ImportError) as error:
        parser.exit(1, f"horse-pose: {error}\n")
    finally:
        if args.show:
            cv2.destroyAllWindows()
    return 0
