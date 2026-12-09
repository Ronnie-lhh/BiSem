import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch


def save_images(images, filename, nrow=10):
    """Save a batch of image tensors as a grid."""
    import torchvision
    torchvision.utils.save_image(images, filename, nrow=nrow)


def save_json(info, filename):
    def to_jsonable(obj):
        if isinstance(obj, dict):
            return {key: to_jsonable(value) for key, value in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [to_jsonable(value) for value in obj]
        if isinstance(obj, torch.Tensor):
            if obj.ndim == 0:
                return obj.item()
            return obj.tolist()
        return obj

    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(info), f, ensure_ascii=False, indent=2)


def save_csv(rows, filename):
    fieldnames = list(rows[0])
    for row in rows[1:]:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_csv(filename):
    with open(filename, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run_cmd(cmd):
    print(" ".join(map(str, cmd)))
    subprocess.run(cmd, check=True)


def parse_rate(rate):
    num, den = rate.split("/")
    return float(num) / float(den)


def probe_video(video_path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,duration,nb_frames,pix_fmt,bit_rate",
        "-show_entries",
        "format=format_name,duration,size,bit_rate",
        "-of",
        "json",
        str(video_path),
    ]
    data = json.loads(subprocess.check_output(cmd))
    stream = data["streams"][0]
    fmt = data["format"]
    fps = parse_rate(stream["avg_frame_rate"])
    duration = float(fmt["duration"])
    size_bytes = int(fmt["size"])
    return {
        "path": str(video_path),
        "codec": stream.get("codec_name"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": fps,
        "duration_sec": duration,
        "nb_frames": stream.get("nb_frames"),
        "pix_fmt": stream.get("pix_fmt"),
        "format": fmt.get("format_name"),
        "size_mb": size_bytes / 1024 / 1024,
        "bitrate_kbps": size_bytes * 8 / duration / 1000 if duration > 0 else np.nan,
    }


def read_video(video_path):
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)

    cap.release()
    if not frames:
        raise RuntimeError(f"no frames found in video: {video_path}")
    return frames, fps, (width, height)


def write_video(frames, video_path, fps, video_codec="h264"):
    import cv2

    video_path = Path(video_path)
    height, width = frames[0].shape[:2]
    raw_video_path = video_path
    if video_codec == "h264":
        raw_video_path = video_path.with_name(f"{video_path.stem}_tmp.mp4")

    writer = cv2.VideoWriter(
        str(raw_video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    for frame in frames:
        writer.write(frame)
    writer.release()

    if video_codec == "h264":
        run_cmd([
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_video_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(video_path),
        ])
        raw_video_path.unlink()


def encode_video(input_video, output_path, codec_args):
    run_cmd([
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_video),
        *codec_args,
        str(output_path),
    ])


def save_result(row, csv_path, json_path=None):
    import pandas as pd

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")
    if json_path is not None:
        json_path = Path(json_path)
        df.to_json(json_path, orient="records", indent=2)
        print(f"Saved: {json_path}")
