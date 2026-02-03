import argparse
import os

import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv


def detect_basketball_local(frame, model, conf, iou, imgsz, apply_filter=True):
    results = model(
        frame,
        classes=[32],  # sports ball
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        verbose=False
    )
    detections = sv.Detections.from_ultralytics(results[0])
    raw_count = len(detections)
    if apply_filter and len(detections) > 0:
        frame_area = frame.shape[0] * frame.shape[1]
        valid_indices = []
        for i in range(len(detections)):
            x1, y1, x2, y2 = detections.xyxy[i]
            width = x2 - x1
            height = y2 - y1
            area = width * height
            aspect_ratio = width / height if height > 0 else 0
            is_right_size = (area > frame_area * 0.0005) and (area < frame_area * 0.08)
            is_roughly_circular = 0.7 < aspect_ratio < 1.3
            if is_right_size and is_roughly_circular:
                valid_indices.append(i)
        if valid_indices:
            detections = detections[valid_indices]
        else:
            detections = sv.Detections.empty()
    return detections, raw_count


def main():
    parser = argparse.ArgumentParser(description="Debug YOLO ball tracking on a clip.")
    parser.add_argument("input", help="Path to input video/clip")
    parser.add_argument("--output", help="Path to output debug mp4")
    parser.add_argument("--max-frames", type=int, default=0, help="Limit frames (0 = full)")
    parser.add_argument("--model", default="yolov8s.pt", help="Ultralytics model path/name")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.20, help="Detection confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="IOU threshold")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--no-track", action="store_true", help="Disable ByteTrack (raw detections)")
    parser.add_argument("--no-filter", action="store_true", help="Disable size/aspect filtering")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        raise SystemExit(f"Input not found: {args.input}")

    output_path = args.output
    if not output_path:
        base, _ = os.path.splitext(args.input)
        output_path = f"{base}_ball_debug.mp4"

    print("Loading YOLOv8 ball model...")
    model = YOLO(args.model)
    tracker = None if args.no_track else sv.ByteTrack()

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise SystemExit("Unable to open input video.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if width <= 0 or height <= 0:
        raise SystemExit("Invalid video dimensions.")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise SystemExit("Unable to open output writer.")

    total_frames = 0
    processed_frames = 0
    frames_with_ball = 0
    conf_sum = 0.0
    longest_streak = 0
    current_streak = 0
    raw_detections = 0
    filtered_detections = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        total_frames += 1
        if args.stride > 1 and (total_frames - 1) % args.stride != 0:
            continue
        processed_frames += 1
        if args.max_frames and total_frames > args.max_frames:
            break

        detections, raw_count = detect_basketball_local(
            frame,
            model,
            args.conf,
            args.iou,
            args.imgsz,
            apply_filter=not args.no_filter
        )
        raw_detections += raw_count
        filtered_detections += len(detections)
        tracked = detections
        if tracker is not None:
            tracked = tracker.update_with_detections(detections)

        if len(tracked) > 0:
            frames_with_ball += 1
            confs = tracked.confidence if tracked.confidence is not None else None
            idx = int(np.argmax(confs)) if confs is not None else 0
            x1, y1, x2, y2 = tracked.xyxy[idx]
            conf = float(confs[idx]) if confs is not None else 0.0
            conf_sum += conf

            cx = int((x1 + x2) / 2.0)
            cy = int((y1 + y2) / 2.0)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
            cv2.circle(frame, (cx, cy), 6, (255, 80, 80), -1)
            cv2.putText(frame, f"ball {conf:.2f}", (int(x1), max(20, int(y1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            current_streak += 1
            longest_streak = max(longest_streak, current_streak)
        else:
            current_streak = 0

        writer.write(frame)

    cap.release()
    writer.release()

    avg_conf = (conf_sum / frames_with_ball) if frames_with_ball else 0.0
    denom = processed_frames or total_frames or 1
    print("Done.")
    print(f"Total frames: {total_frames}")
    print(f"Processed frames: {processed_frames}")
    print(f"Frames with ball: {frames_with_ball}")
    print(f"Coverage: {frames_with_ball / denom * 100.0:.1f}%")
    print(f"Avg confidence: {avg_conf:.3f}")
    print(f"Longest streak: {longest_streak} frames")
    print(f"Raw detections: {raw_detections}")
    print(f"Filtered detections: {filtered_detections}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
