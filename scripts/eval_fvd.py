import argparse
import json
import os

import numpy as np
import tensorflow.compat.v1 as tf
import torch
from torch.utils.data import DataLoader

from models import SemanticCommunication
from scripts import frechet_video_distance as fvd
from utils.common import set_seed
from utils.config import parse_args_with_config
from utils.constants import IMAGENET_MEAN, IMAGENET_STD
from utils.io import load_csv, save_csv, save_json

tf.disable_v2_behavior()

FVD_BATCH_SIZE = 16
FVD_RESOLUTION = (224, 224)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate FVD with the official TensorFlow implementation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", type=str, default="VIRAT")
    parser.add_argument("--clip-len", type=int, default=16)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--clip-step", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--snr-test", type=int, nargs="+", default=[0, 5, 10, 15, 20, 25])
    parser.add_argument("--use-keyframes", action="store_true")
    parser.add_argument("--num-keyframes", type=int, default=4)
    parser.add_argument("--channel-dim", type=int, default=768)
    parser.add_argument("--exp-dir", type=str)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--channel", choices=["awgn", "rayleigh", "rician"], default="awgn")
    parser.add_argument("--use-quant", action="store_true")
    parser.add_argument("--a-mode", choices=["int8", "b1.58", "b1"], default="int8")
    parser.add_argument("--w-mode", choices=["b1.58", "b1"], default="b1.58")
    return parse_args_with_config(parser, required=["exp_dir"])


def clips_to_uint8_videos(clips):
    videos = (clips.clamp(0, 1) * 255.0).round().to(torch.uint8)
    return videos.permute(0, 1, 3, 4, 2).cpu().numpy()


def pad_videos(videos, batch_size=FVD_BATCH_SIZE):
    pad = (-videos.shape[0]) % batch_size
    if pad == 0:
        return videos
    return np.concatenate([videos, np.repeat(videos[-1:], pad, axis=0)], axis=0)


def build_fvd_graph(video_length, frame_height, frame_width):
    graph = tf.Graph()
    with graph.as_default():
        videos_ph = tf.placeholder(
            tf.uint8,
            shape=[FVD_BATCH_SIZE, video_length, frame_height, frame_width, 3],
            name="videos",
        )
        embeddings = fvd.create_id3_embedding(
            fvd.preprocess(videos_ph, FVD_RESOLUTION),
        )
        real_embeddings_ph = tf.placeholder(tf.float32, shape=[None, None], name="real_embeddings")
        fake_embeddings_ph = tf.placeholder(tf.float32, shape=[None, None], name="fake_embeddings")
        fvd_op = fvd.calculate_fvd(real_embeddings_ph, fake_embeddings_ph)
        init_op = tf.group(tf.global_variables_initializer(), tf.tables_initializer())
    return graph, videos_ph, embeddings, real_embeddings_ph, fake_embeddings_ph, fvd_op, init_op


def extract_embeddings(videos, session, videos_ph, embeddings_op):
    original_count = videos.shape[0]
    videos = pad_videos(videos)
    embeddings = []
    for start in range(0, videos.shape[0], FVD_BATCH_SIZE):
        batch = videos[start : start + FVD_BATCH_SIZE]
        embeddings.append(session.run(embeddings_op, feed_dict={videos_ph: batch}))
    return np.concatenate(embeddings, axis=0)[:original_count]


def save_fvd_results(exp_dir, dataset, fvd_dict, avg_fvd):
    fvd_rows = [{"snr": snr, "fvd": fvd} for snr, fvd in fvd_dict.items()]
    fvd_info = {
        "dataset": dataset,
        "metrics": fvd_rows,
        "overall": {"fvd": avg_fvd},
    }

    fvd_csv = os.path.join(exp_dir, "test_fvd_results.csv")
    fvd_json = os.path.join(exp_dir, "test_fvd_results.json")
    save_csv(fvd_rows, fvd_csv)
    save_json(fvd_info, fvd_json)

    test_csv = os.path.join(exp_dir, "test_results.csv")
    test_json = os.path.join(exp_dir, "test_results.json")
    if os.path.exists(test_csv):
        fvd_by_snr = {snr: fvd for snr, fvd in fvd_dict.items()}
        result_rows = load_csv(test_csv)
        for row in result_rows:
            row.pop("fvd", None)
            row["fvd"] = fvd_by_snr[int(float(row["snr"]))]
        save_csv(result_rows, test_csv)

        with open(test_json, "r", encoding="utf-8") as f:
            result_info = json.load(f)
        for row in result_info["metrics"]:
            row["fvd"] = fvd_by_snr[int(row["snr"])]
        result_info["overall"]["fvd"] = avg_fvd
        save_json(result_info, test_json)

        os.remove(fvd_csv)
        os.remove(fvd_json)
        print(f"Merged FVD results into {test_csv} and {test_json}.")
    else:
        print(f"Saved FVD results to {fvd_csv} and {fvd_json}.")


def eval_fvd(
    model,
    test_loader,
    *,
    snr_test=(0, 5, 10, 15, 20, 25),
    exp_dir="outputs/exp-xxx",
    use_quant=False,
    dataset="VIRAT",
    device=torch.device("cuda"),
):
    ckpt_name = "sc_vit_quant_best.pth" if use_quant else "sc_vit_best.pth"
    ckpt_path = os.path.join(exp_dir, "checkpoints", ckpt_name)

    print(f"Using device: {device}")
    print("Using TensorFlow FVD implementation.")

    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint, strict=True)
    print(f"Loaded model from {ckpt_path}")

    model.to(device)
    model.eval()

    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)

    real_videos = []
    fake_videos = {snr: [] for snr in snr_test}

    print("Collecting real and reconstructed videos...")
    with torch.inference_mode():
        for x, _ in test_loader:
            x = x.to(device)
            x_vis = (x * std + mean).clamp(0, 1)
            real_videos.append(clips_to_uint8_videos(x_vis))

            for snr in snr_test:
                rec = model(x, snr)
                rec_vis = (rec * std + mean).clamp(0, 1)
                fake_videos[snr].append(clips_to_uint8_videos(rec_vis))

    real_videos = np.concatenate(real_videos, axis=0)
    fake_videos = {
        snr: np.concatenate(fake_videos[snr], axis=0)
        for snr in snr_test
    }

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    graph, videos_ph, embeddings_op, real_embeddings_ph, fake_embeddings_ph, fvd_op, init_op = (
        build_fvd_graph(real_videos.shape[1], real_videos.shape[2], real_videos.shape[3])
    )
    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    config.allow_soft_placement = True
    if device.type == "cuda" and device.index is not None:
        config.gpu_options.visible_device_list = str(device.index)
    else:
        config.device_count["GPU"] = 0

    with tf.Session(graph=graph, config=config) as session:
        session.run(init_op)
        print("Extracting real video embeddings...")
        real_embeddings = extract_embeddings(real_videos, session, videos_ph, embeddings_op)
        fvd_dict = {}
        for snr in snr_test:
            print(f"Extracting reconstructed video embeddings for SNR={snr}...")
            fake_embeddings = extract_embeddings(fake_videos[snr], session, videos_ph, embeddings_op)
            fvd_dict[snr] = float(
                session.run(
                    fvd_op,
                    feed_dict={
                        real_embeddings_ph: real_embeddings,
                        fake_embeddings_ph: fake_embeddings,
                    },
                )
            )

    avg_fvd = float(np.mean(list(fvd_dict.values())))

    print("=" * 50)
    for snr in snr_test:
        print(f"FVD on {dataset} val set @ SNR={snr}: {fvd_dict[snr]:.4f}")
    print(f"Average FVD on {dataset} val set over all SNRs: {avg_fvd:.4f}")
    print("=" * 50)
    save_fvd_results(exp_dir, dataset, fvd_dict, avg_fvd)


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.clip_len < 16:
        raise ValueError("TensorFlow FVD with TF-Hub I3D requires clip_len >= 16.")

    snr_test = tuple(args.snr_test)
    device = torch.device(f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")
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

    if args.dataset == "VIRAT":
        from data import ViratDataset
        dataset = ViratDataset(
            root="data/virat",
            train=False,
            clip_len=args.clip_len,
            frame_stride=args.frame_stride,
            clip_step=args.clip_step,
        )
        print("test clips:", len(dataset))
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    test_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    eval_fvd(
        model,
        test_loader,
        snr_test=snr_test,
        exp_dir=args.exp_dir,
        use_quant=args.use_quant,
        dataset=args.dataset,
        device=device,
    )


if __name__ == "__main__":
    main()
