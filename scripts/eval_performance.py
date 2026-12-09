import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / "checkpoints" / "torch"))

import torch
from torch.utils.data import DataLoader

from data import ViratDataset
from models import SemanticCommunication
from utils.common import flatten_batch_frames, set_seed
from utils.constants import IMAGENET_MEAN, IMAGENET_STD
from utils.io import save_csv, save_images, save_json
from utils.metrics import build_fid, build_lpips, lpips_score, ms_ssim, update_fid


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate reconstruction on a VIRAT split.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--exp-dir", required=True)
    parser.add_argument("--data", choices=["val", "eval"], default="eval")
    parser.add_argument("--clip-len", type=int, default=16)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--clip-step", type=int, default=None)
    parser.add_argument("--use-keyframes", action="store_true")
    parser.add_argument("--num-keyframes", type=int, default=4)
    parser.add_argument("--channel-dim", type=int, default=64)
    parser.add_argument("--channel", choices=["awgn", "rayleigh", "rician"], default="awgn")
    parser.add_argument("--use-quant", action="store_true")
    parser.add_argument("--a-mode", choices=["int8", "b1.58", "b1"], default="int8")
    parser.add_argument("--w-mode", choices=["b1.58", "b1"], default="b1.58")
    parser.add_argument("--snr", type=int, nargs="+", default=[0, 5, 10, 15, 20, 25])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-images", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(f"cuda:{args.device_id}")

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
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"), strict=True)
    model.to(device).eval()

    dataset = ViratDataset(
        root=str(ROOT / "data" / "virat"),
        split=args.data,
        clip_len=args.clip_len,
        frame_stride=args.frame_stride,
        clip_step=args.clip_step,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    precision = f"{args.w_mode}_{args.a_mode}" if args.use_quant else "fp32"
    method = f"{precision}_{'keyframe' if args.use_keyframes else 'frame'}"
    parts = [
        f"virat_{args.data}",
        "bisem",
        args.channel,
        f"clen{args.clip_len}",
        f"kf{args.num_keyframes}" if args.use_keyframes else "nokf",
        f"cdim{args.channel_dim}",
    ]
    if args.use_quant:
        parts.extend([
            "quant",
            f"w{args.w_mode.removeprefix('b')}",
            f"a{args.a_mode.removeprefix('int').removeprefix('b')}",
        ])
    else:
        parts.append("fp32")
    result_name = "_".join(parts)
    exp_dir = Path(args.exp_dir)
    image_dir = exp_dir / f"{result_name}_images"

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 1, 3, 1, 1)
    lpips_metric = build_lpips(device=device)
    fid_metrics = {snr: build_fid(device=device) for snr in args.snr}
    totals = {snr: {"psnr": 0.0, "ms_ssim": 0.0, "lpips": 0.0, "frames": 0} for snr in args.snr}
    keyframe_records = []

    print(f"clips={len(dataset)} ckpt={args.ckpt}")
    with torch.inference_mode():
        for step, (x, meta) in enumerate(loader, 1):
            x = x.to(device, non_blocking=True)
            target = flatten_batch_frames((x * std + mean).clamp(0, 1))
            frame_count = target.shape[0]

            for snr in args.snr:
                output = model(x, snr, return_details=args.use_keyframes)
                recon = output["recon_full"] if args.use_keyframes else output
                recon_clips = (recon * std + mean).clamp(0, 1)
                recon = flatten_batch_frames(recon_clips)
                frame_mse = (target - recon).square().flatten(1).mean(1)
                totals[snr]["psnr"] += (-10 * torch.log10(frame_mse)).sum().item()
                totals[snr]["ms_ssim"] += ms_ssim(target, recon) * frame_count
                totals[snr]["lpips"] += lpips_score(target, recon, lpips_metric, batch_size=32) * frame_count
                totals[snr]["frames"] += frame_count
                update_fid(target, fid_metrics[snr], real=True, batch_size=32)
                update_fid(recon, fid_metrics[snr], real=False, batch_size=32)

                if args.use_keyframes and snr == args.snr[0]:
                    for i, scene in enumerate(meta["scene"]):
                        keyframe_records.append({
                            "scene": scene,
                            "video_name": meta["video_name"][i],
                            "start_frame": int(meta["start"][i]),
                            "frame_scores": output["scores"][i].cpu(),
                            "keyframe_indices": output["indices"][i].cpu(),
                        })

                if args.save_images:
                    for i, scene in enumerate(meta["scene"]):
                        filename = f"start{int(meta['start'][i]):06d}_snr{snr}.png"
                        path = image_dir / scene / meta["video_name"][i] / filename
                        path.parent.mkdir(parents=True, exist_ok=True)
                        save_images(recon_clips[i].cpu(), path, nrow=args.clip_len)

            print(f"\r[{step}/{len(loader)}]", end="", flush=True)
    print()

    rows = []
    for snr in args.snr:
        values = totals[snr]
        frames = values["frames"]
        row = {
            "method": method,
            "data": args.data,
            "snr_db": snr,
            "psnr_db": values["psnr"] / frames,
            "ms_ssim": values["ms_ssim"] / frames,
            "lpips": values["lpips"] / frames,
            "fid": float(fid_metrics[snr].compute().item()),
            "clips": len(dataset),
            "frames": frames,
        }
        rows.append(row)
        print(
            f"SNR={snr:>2} dB | PSNR={row['psnr_db']:.2f} dB | "
            f"MS-SSIM={row['ms_ssim']:.4f} | LPIPS={row['lpips']:.4f} | FID={row['fid']:.4f}"
        )

    overall = {
        metric: sum(row[metric] for row in rows) / len(rows)
        for metric in ("psnr_db", "ms_ssim", "lpips", "fid")
    }
    print(
        f"Overall | PSNR={overall['psnr_db']:.2f} dB | "
        f"MS-SSIM={overall['ms_ssim']:.4f} | LPIPS={overall['lpips']:.4f} | FID={overall['fid']:.4f}"
    )
    csv_rows = rows + [{
        "method": method,
        "data": args.data,
        "snr_db": "overall",
        **overall,
        "clips": len(dataset),
        "frames": rows[0]["frames"],
    }]
    info = {
        "name": result_name,
        "method": method,
        "ckpt": args.ckpt,
        "dataset": f"VIRAT-{args.data}",
        "clip_len": args.clip_len,
        "frame_stride": args.frame_stride,
        "clip_step": dataset.clip_step,
        "use_quant": args.use_quant,
        "a_mode": args.a_mode,
        "w_mode": args.w_mode,
        "use_keyframes": args.use_keyframes,
        "num_keyframes": args.num_keyframes if args.use_keyframes else 16,
        "channel_dim": args.channel_dim,
        "channel": args.channel,
        "seed": args.seed,
        "save_images": args.save_images,
        "metrics": rows,
        "overall": overall,
    }
    save_csv(csv_rows, exp_dir / f"{result_name}.csv")
    save_json(info, exp_dir / f"{result_name}.json")
    if args.use_keyframes:
        save_json(keyframe_records, exp_dir / f"{result_name}_keyframes.json")
    print(f"saved to {exp_dir / result_name}")


if __name__ == "__main__":
    main()
