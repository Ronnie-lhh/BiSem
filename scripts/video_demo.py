import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / "checkpoints" / "torch"))

import cv2
import numpy as np
import torch

from models import SemanticCommunication
from utils.common import set_seed
from utils.config import parse_args_with_config
from utils.constants import IMAGENET_MEAN, IMAGENET_STD
from utils.io import save_json
from utils.metrics import build_lpips, lpips_score, ms_ssim, psnr


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-video", type=str)
    parser.add_argument("--output-dir", type=str)
    parser.add_argument("--exp-dir", type=str)
    parser.add_argument("--snr", type=int, default=10)
    parser.add_argument("--clip-len", type=int, default=16)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--clip-step", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--use-keyframes", action="store_true")
    parser.add_argument("--num-keyframes", type=int, default=4)
    parser.add_argument("--channel-dim", type=int, default=768)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--channel", choices=["awgn", "rayleigh", "rician"], default="awgn")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-quant", action="store_true")
    parser.add_argument("--a-mode", choices=["int8", "b1.58", "b1"], default="int8")
    parser.add_argument("--w-mode", choices=["b1.58", "b1"], default="b1.58")
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument("--video-codec", type=str, choices=["mp4v", "h264"], default="mp4v")
    return parse_args_with_config(parser, required=["input_video", "output_dir", "exp_dir"])


def load_model(args, device):
    model = SemanticCommunication(
        clip_len=args.clip_len,
        num_keyframes=args.num_keyframes,
        use_keyframes=args.use_keyframes,
        use_quant=args.use_quant,
        a_mode=args.a_mode,
        w_mode=args.w_mode,
        channel_dim=args.channel_dim,
        channel=args.channel,
    )
    ckpt_name = "sc_vit_quant_best.pth" if args.use_quant else "sc_vit_best.pth"
    ckpt_path = Path(args.exp_dir) / "checkpoints" / ckpt_name
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint, strict=True)
    model.to(device)
    model.eval()
    print(f"Loaded model from {ckpt_path}")
    return model


def read_video(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()

    if not frames:
        raise RuntimeError(f"no frames found in video: {video_path}")

    if fps <= 0:
        fps = 25.0

    return frames, fps, (width, height)


def preprocess_frame(frame_bgr, image_size, mean, std):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_rgb = cv2.resize(frame_rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(frame_rgb).float().permute(2, 0, 1) / 255.0
    tensor = (tensor - mean) / std
    preprocessed_frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    return tensor, preprocessed_frame


def build_clips(frames, clip_len, frame_stride, clip_step, image_size):
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    frame_tensors = []
    preprocessed_frames = []

    for frame in frames:
        tensor, preprocessed_frame = preprocess_frame(frame, image_size, mean, std)
        frame_tensors.append(tensor)
        preprocessed_frames.append(preprocessed_frame)

    clip_step = clip_step if clip_step is not None else clip_len * frame_stride
    required_span = 1 + (clip_len - 1) * frame_stride

    starts = []
    if len(frame_tensors) < required_span:
        starts.append(0)
    else:
        last_start = len(frame_tensors) - required_span
        starts = list(range(0, last_start + 1, clip_step))
        if not starts or starts[-1] != last_start:
            starts.append(last_start)

    clips = []
    for start in starts:
        clip_frames = []
        for offset in range(clip_len):
            frame_idx = min(start + offset * frame_stride, len(frame_tensors) - 1)
            clip_frames.append(frame_tensors[frame_idx])
        clips.append(torch.stack(clip_frames, dim=0))

    return clips, starts, preprocessed_frames


def reconstruct_frames(model, clips, starts, preprocessed_frames, clip_len, frame_stride, batch_size, snr, device, video_name):
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 1, 3, 1, 1)

    num_frames = len(preprocessed_frames)
    frame_sums = [None] * num_frames
    frame_counts = [0] * num_frames
    clip_records = []

    with torch.inference_mode():
        for start_idx in range(0, len(clips), batch_size):
            batch_clips = clips[start_idx:start_idx + batch_size]
            batch_starts = starts[start_idx:start_idx + batch_size]
            batch = torch.stack(batch_clips, dim=0).to(device)
            output = model(batch, snr, return_details=True)
            rec = (output["recon_full"] * std + mean).clamp(0, 1).cpu()

            if model.use_keyframes:
                batch_vis = (batch * std + mean).clamp(0, 1).cpu()
                target_key_vis = (output["target_key"] * std + mean).clamp(0, 1).cpu()
                recon_key_vis = (output["recon_key"] * std + mean).clamp(0, 1).cpu()
                scores = output["scores"].cpu()
                indices = output["indices"].cpu()
                rx_indices = output["rx_indices"].cpu()

            for local_idx, (clip, clip_start) in enumerate(zip(rec, batch_starts)):
                for offset, frame in enumerate(clip):
                    frame_idx = min(clip_start + offset * frame_stride, num_frames - 1)
                    frame_bgr = cv2.cvtColor(
                        (frame.permute(1, 2, 0).numpy() * 255.0).astype(np.float32),
                        cv2.COLOR_RGB2BGR,
                    )
                    if frame_sums[frame_idx] is None:
                        frame_sums[frame_idx] = frame_bgr
                    else:
                        frame_sums[frame_idx] += frame_bgr
                    frame_counts[frame_idx] += 1

                if model.use_keyframes:
                    clip_records.append({
                        "video_name": video_name,
                        "clip_id": start_idx + local_idx,
                        "start_frame": int(clip_start),
                        "snr": snr,
                        "frame_scores": scores[local_idx],
                        "keyframe_indices": indices[local_idx],
                        "rx_keyframe_indices": rx_indices[local_idx],
                        "clip_psnr": psnr(batch_vis[local_idx], rec[local_idx]),
                        "keyframe_psnr": psnr(target_key_vis[local_idx], recon_key_vis[local_idx]),
                    })

    recon_frames = []
    for frame_sum, count, fallback_frame in zip(frame_sums, frame_counts, preprocessed_frames):
        if count == 0:
            recon_frames.append(fallback_frame)
        else:
            recon_frames.append((frame_sum / count).round().clip(0, 255).astype(np.uint8))

    return recon_frames, clip_records


def save_frames(frames, frames_dir):
    frames_dir.mkdir(parents=True, exist_ok=True)
    for idx, frame in enumerate(frames):
        frame_path = frames_dir / f"{idx:06d}.png"
        cv2.imwrite(str(frame_path), frame)
    print(f"Saved {len(frames)} frames to {frames_dir}")


def write_video(frames, video_path, fps, video_codec):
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
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(raw_video_path),
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                str(video_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        raw_video_path.unlink()

    print(f"Saved video to {video_path}")


def frames_to_tensor(frames):
    tensors = []
    for frame in frames:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(frame_rgb).float().permute(2, 0, 1) / 255.0
        tensors.append(tensor)
    return torch.stack(tensors, dim=0)


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    input_video = Path(args.input_video)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / "recon_frames"
    preprocessed_video = output_dir / "raw_pre.mp4"
    preprocessed_restored_video = output_dir / "raw_pre_restored.mp4"
    output_video = output_dir / "recon.mp4"
    output_restored_video = output_dir / "recon_restored.mp4"

    model = load_model(args, device)
    lpips_metric = build_lpips(device=device)
    raw_frames, fps, original_size = read_video(input_video)
    print(f"Read {len(raw_frames)} frames from {input_video}")

    clips, starts, preprocessed_frames = build_clips(
        raw_frames,
        args.clip_len,
        args.frame_stride,
        args.clip_step,
        args.image_size,
    )
    actual_clip_step = args.clip_step if args.clip_step is not None else args.clip_len * args.frame_stride
    print(
        f"Built {len(clips)} clips with clip_len={args.clip_len}, "
        f"frame_stride={args.frame_stride}, clip_step={actual_clip_step}"
    )
    if args.use_keyframes:
        print(f"use_keyframes={args.use_keyframes}, num_keyframes={args.num_keyframes}, keyframe_ratio={args.num_keyframes}/{args.clip_len}")

    write_video(preprocessed_frames, preprocessed_video, fps, args.video_codec)

    preprocessed_restored_frames = [
        cv2.resize(frame, original_size, interpolation=cv2.INTER_CUBIC)
        for frame in preprocessed_frames
    ]
    write_video(preprocessed_restored_frames, preprocessed_restored_video, fps, args.video_codec)

    recon_frames, clip_records = reconstruct_frames(
        model,
        clips,
        starts,
        preprocessed_frames,
        args.clip_len,
        args.frame_stride,
        args.batch_size,
        args.snr,
        device,
        input_video.name,
    )
    preprocessed_tensor = frames_to_tensor(preprocessed_frames)
    recon_tensor = frames_to_tensor(recon_frames)
    video_psnr = psnr(preprocessed_tensor, recon_tensor)
    video_ms_ssim = ms_ssim(preprocessed_tensor, recon_tensor)
    video_lpips = lpips_score(
        preprocessed_tensor.to(device),
        recon_tensor.to(device),
        lpips_metric,
        batch_size=args.batch_size,
    )
    print(f"PSNR(preprocessed -> reconstructed): {video_psnr:.2f} dB")
    print(f"MS-SSIM(preprocessed -> reconstructed): {video_ms_ssim:.4f}")
    print(f"LPIPS(preprocessed -> reconstructed): {video_lpips:.4f}")

    write_video(recon_frames, output_video, fps, args.video_codec)

    recon_restored_frames = [
        cv2.resize(frame, original_size, interpolation=cv2.INTER_CUBIC)
        for frame in recon_frames
    ]

    if args.save_frames:
        save_frames(recon_frames, frames_dir)

    write_video(recon_restored_frames, output_restored_video, fps, args.video_codec)

    if args.use_keyframes:
        save_json(clip_records, output_dir / "keyframes.json")


if __name__ == "__main__":
    main()
