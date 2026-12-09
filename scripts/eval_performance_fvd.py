import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / "checkpoints" / "torch"))

import numpy as np
import tensorflow.compat.v1 as tf
import torch
from torch.utils.data import DataLoader

from data import ViratDataset
from models import SemanticCommunication
from scripts import frechet_video_distance as fvd
from utils.common import set_seed
from utils.constants import IMAGENET_MEAN, IMAGENET_STD
from utils.io import load_csv, save_csv, save_json

tf.disable_v2_behavior()

FVD_BATCH_SIZE = 16
FVD_RESOLUTION = (224, 224)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate FVD on a VIRAT split.")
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
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def clips_to_uint8(clips):
    clips = (clips.clamp(0, 1) * 255).round().to(torch.uint8)
    return clips.permute(0, 1, 3, 4, 2).cpu().numpy()


def build_graph(clip_len):
    graph = tf.Graph()
    with graph.as_default():
        videos = tf.placeholder(
            tf.uint8,
            [FVD_BATCH_SIZE, clip_len, 224, 224, 3],
            name="videos",
        )
        embeddings = fvd.create_id3_embedding(fvd.preprocess(videos, FVD_RESOLUTION))
        real_embeddings = tf.placeholder(tf.float32, [None, None], name="real_embeddings")
        fake_embeddings = tf.placeholder(tf.float32, [None, None], name="fake_embeddings")
        distance = fvd.calculate_fvd(real_embeddings, fake_embeddings)
        init = tf.group(tf.global_variables_initializer(), tf.tables_initializer())
    return graph, videos, embeddings, real_embeddings, fake_embeddings, distance, init


def extract_embeddings(videos, session, placeholder, operation):
    count = len(videos)
    pad = (-count) % FVD_BATCH_SIZE
    if pad:
        videos = np.concatenate([videos, np.repeat(videos[-1:], pad, axis=0)])
    embeddings = [
        session.run(operation, feed_dict={placeholder: videos[start:start + FVD_BATCH_SIZE]})
        for start in range(0, len(videos), FVD_BATCH_SIZE)
    ]
    return np.concatenate(embeddings)[:count]


def result_name(args):
    parts = [
        f"virat_{args.data}",
        "sc",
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
    return "_".join(parts)


def merge_results(args, fvd_by_snr):
    name = result_name(args)
    csv_path = Path(args.exp_dir) / f"{name}.csv"
    json_path = Path(args.exp_dir) / f"{name}.json"
    overall = float(np.mean(list(fvd_by_snr.values())))

    rows = load_csv(csv_path)
    for row in rows:
        row["fvd"] = overall if row["snr_db"] == "overall" else fvd_by_snr[int(float(row["snr_db"]))]
    save_csv(rows, csv_path)

    with open(json_path, "r", encoding="utf-8") as file:
        info = json.load(file)
    for row in info["metrics"]:
        row["fvd"] = fvd_by_snr[int(row["snr_db"])]
    info["overall"]["fvd"] = overall
    save_json(info, json_path)
    return name, overall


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

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 1, 3, 1, 1)
    real_videos = []
    fake_videos = {snr: [] for snr in args.snr}

    print(f"clips={len(dataset)} ckpt={args.ckpt}")
    with torch.inference_mode():
        for step, (x, _) in enumerate(loader, 1):
            x = x.to(device, non_blocking=True)
            real_videos.append(clips_to_uint8(x * std + mean))
            for snr in args.snr:
                fake_videos[snr].append(clips_to_uint8(model(x, snr) * std + mean))
            print(f"\rCollecting [{step}/{len(loader)}]", end="", flush=True)
    print()

    real_videos = np.concatenate(real_videos)
    fake_videos = {snr: np.concatenate(videos) for snr, videos in fake_videos.items()}
    del model
    torch.cuda.empty_cache()

    graph, videos, embeddings, real_embeddings, fake_embeddings, distance, init = build_graph(args.clip_len)
    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    config.gpu_options.visible_device_list = str(args.device_id)
    config.allow_soft_placement = True

    with tf.Session(graph=graph, config=config) as session:
        session.run(init)
        print("Extracting real embeddings...")
        real_features = extract_embeddings(real_videos, session, videos, embeddings)
        fvd_by_snr = {}
        for snr in args.snr:
            print(f"Extracting reconstructed embeddings @ SNR={snr}...")
            fake_features = extract_embeddings(fake_videos[snr], session, videos, embeddings)
            fvd_by_snr[snr] = float(session.run(
                distance,
                feed_dict={real_embeddings: real_features, fake_embeddings: fake_features},
            ))

    name, overall = merge_results(args, fvd_by_snr)
    for snr, value in fvd_by_snr.items():
        print(f"SNR={snr:>2} dB | FVD={value:.4f}")
    print(f"Overall | FVD={overall:.4f}")
    print(f"merged into {Path(args.exp_dir) / name}")


if __name__ == "__main__":
    main()
