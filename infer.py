import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(ROOT / "checkpoints" / "torch"))

import numpy as np
import torch
from torch.utils.data import DataLoader

from models import SemanticCommunication
from utils.common import flatten_batch_frames, set_seed
from utils.config import parse_args_with_config
from utils.constants import IMAGENET_MEAN, IMAGENET_STD
from utils.io import load_csv, save_csv, save_images, save_json
from utils.metrics import build_fid, update_fid, build_lpips, lpips_score, ms_ssim, psnr
from utils.profile import count_params, measure_macs_params_thop


def parse_args():
    parser = argparse.ArgumentParser()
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


def infer(model, test_loader, *,
          snr_test=(0, 5, 10, 15, 20, 25),
          exp_dir="outputs/exp-xxx",
          use_quant=False,
          dataset="VIRAT",
          input_shape=(1, 8, 3, 224, 224),
          device=torch.device("cuda")):
    save_img_dir = os.path.join(exp_dir, "test_images")
    os.makedirs(save_img_dir, exist_ok=True)
    ckpt_name = "sc_vit_quant_best.pth" if use_quant else "sc_vit_best.pth"
    ckpt_path = os.path.join(exp_dir, "checkpoints", ckpt_name)

    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint, strict=True)
    model.to(device)
    model.eval()

    model_core = model.module if isinstance(model, torch.nn.DataParallel) else model
    if model_core.use_keyframes:
        save_key_dir = os.path.join(exp_dir, "test_keyframes")
        os.makedirs(save_key_dir, exist_ok=True)
        scene_key_records = {}
    fid_metrics = {snr: build_fid(device=device) for snr in snr_test}
    lpips_metric = build_lpips(device=device)
    fid_batch_size = 32

    total_p, trainable_p = count_params(model_core)
    se_p = sum(p.numel() for p in model_core.SE.parameters())
    sd_p = sum(p.numel() for p in model_core.SD.parameters())

    print("=" * 50)
    print("[Model Params]")
    print(f"Total params         : {total_p:,}")
    print(f"Trainable params     : {trainable_p:,}")
    print(f"SC Encoder params    : {se_p:,}")
    print(f"SC Decoder params    : {sd_p:,}")
    if model_core.use_keyframes:
        selector_p = sum(p.numel() for p in model_core.KFS.parameters())
        interpolator_p = sum(p.numel() for p in model_core.VFI.parameters())
        print(f"KFS module params    : {selector_p:,}")
        print(f"VFI module params    : {interpolator_p:,}")
        print(f"Keyframe ratio       : {model_core.num_keyframes}/{model_core.clip_len}")

    macs, thop_params = measure_macs_params_thop(
        model_core,
        snr=snr_test[0],
        device=device,
        input_shape=input_shape,
    )
    print("[Compute Cost] (input=" + "x".join(map(str, input_shape[1:])) + ")")
    print(f"THOP params       : {thop_params:,}")
    print(f"MACs              : {macs:,.0f}")
    print(f"FLOPs (~2*MACs)   : {2 * macs:,.0f}")
    print("=" * 50)

    mean = torch.tensor(IMAGENET_MEAN).view(1, 1, 3, 1, 1).to(device)
    std = torch.tensor(IMAGENET_STD).view(1, 1, 3, 1, 1).to(device)

    psnr_dict = {snr: [] for snr in snr_test}
    ms_ssim_dict = {snr: [] for snr in snr_test}
    lpips_dict = {snr: [] for snr in snr_test}
    if model_core.use_keyframes:
        key_psnr_dict = {snr: [] for snr in snr_test}
        selected_score_dict = {snr: [] for snr in snr_test}
    scene_psnr_dict = {}
    scene_ms_ssim_dict = {}
    scene_lpips_dict = {}
    saved_scenes = set()

    with torch.no_grad():
        for x, meta in test_loader:
            scenes = meta["scene"]
            video_names = meta["video_name"]
            starts = meta["start"]
            x = x.to(device)

            scene_to_index = {}
            for i, scene in enumerate(scenes):
                if scene not in saved_scenes and scene not in scene_to_index:
                    scene_to_index[scene] = i

            x_vis = (x * std + mean).clamp(0, 1)
            x_frames = flatten_batch_frames(x_vis)

            for scene, i in scene_to_index.items():
                scene_dir = os.path.join(save_img_dir, scene)
                os.makedirs(scene_dir, exist_ok=True)
                raw_img_name = "raw_quant.png" if use_quant else "raw.png"
                save_images(
                    flatten_batch_frames(x_vis[i:i + 1].cpu()),
                    os.path.join(scene_dir, raw_img_name),
                    nrow=4,
                )

            for snr in snr_test:
                output = model(x, snr, return_details=True)
                recon_full = output["recon_full"]
                recon_full_vis = (recon_full * std + mean).clamp(0, 1)
                recon_frames = flatten_batch_frames(recon_full_vis)

                update_fid(x_frames, fid_metrics[snr], real=True, batch_size=fid_batch_size)
                update_fid(recon_frames, fid_metrics[snr], real=False, batch_size=fid_batch_size)

                psnr_dict[snr].append(psnr(x_frames, recon_frames))
                ms_ssim_dict[snr].append(ms_ssim(x_frames, recon_frames))
                lpips_dict[snr].append(lpips_score(x_frames, recon_frames, lpips_metric))
                if model_core.use_keyframes:
                    target_key_vis = (output["target_key"] * std + mean).clamp(0, 1)
                    recon_key_vis = (output["recon_key"] * std + mean).clamp(0, 1)
                    key_psnr_dict[snr].append(
                        psnr(flatten_batch_frames(target_key_vis), flatten_batch_frames(recon_key_vis))
                    )
                    selected_score_dict[snr].append(
                        torch.gather(output["scores"], 1, output["indices"]).mean().item()
                    )
                    for i, scene in enumerate(scenes):
                        if scene not in scene_key_records:
                            scene_key_records[scene] = {test_snr: [] for test_snr in snr_test}
                        scene_key_records[scene][snr].append({
                            "video_name": video_names[i],
                            "start_frame": int(starts[i]),
                            "snr": snr,
                            "frame_scores": output["scores"][i].detach().cpu(),
                            "keyframe_indices": output["indices"][i].detach().cpu(),
                            "rx_keyframe_indices": output["rx_indices"][i].detach().cpu(),
                            "clip_psnr": psnr(x_vis[i], recon_full_vis[i]),
                            "keyframe_psnr": psnr(target_key_vis[i], recon_key_vis[i]),
                        })

                for i, scene in enumerate(scenes):
                    sample_raw = x_vis[i]
                    sample_rec = recon_full_vis[i]
                    sample_psnr = psnr(sample_raw, sample_rec)
                    sample_ms_ssim = ms_ssim(sample_raw, sample_rec)
                    sample_lpips = lpips_score(sample_raw, sample_rec, lpips_metric)

                    if scene not in scene_psnr_dict:
                        scene_psnr_dict[scene] = {s: [] for s in snr_test}
                    if scene not in scene_ms_ssim_dict:
                        scene_ms_ssim_dict[scene] = {s: [] for s in snr_test}
                    if scene not in scene_lpips_dict:
                        scene_lpips_dict[scene] = {s: [] for s in snr_test}

                    scene_psnr_dict[scene][snr].append(sample_psnr)
                    scene_ms_ssim_dict[scene][snr].append(sample_ms_ssim)
                    scene_lpips_dict[scene][snr].append(sample_lpips)

                for scene, i in scene_to_index.items():
                    scene_dir = os.path.join(save_img_dir, scene)
                    rec_img_name = f"rec_quant_snr_{snr}.png" if use_quant else f"rec_snr_{snr}.png"
                    save_images(
                        flatten_batch_frames(recon_full_vis[i:i + 1].cpu()),
                        os.path.join(scene_dir, rec_img_name),
                        nrow=4,
                    )
                    if model_core.use_keyframes:
                        key_dir = os.path.join(save_key_dir, scene)
                        os.makedirs(key_dir, exist_ok=True)
                        if snr == snr_test[0]:
                            save_images(
                                flatten_batch_frames(x_vis[i:i + 1].cpu()),
                                os.path.join(key_dir, "raw_full.png"),
                                nrow=model_core.clip_len,
                            )
                            save_images(
                                flatten_batch_frames(target_key_vis[i:i + 1].cpu()),
                                os.path.join(key_dir, "raw_key.png"),
                                nrow=model_core.num_keyframes,
                            )
                        save_images(
                            flatten_batch_frames(recon_full_vis[i:i + 1].cpu()),
                            os.path.join(key_dir, f"recon_full_snr_{snr}.png"),
                            nrow=model_core.clip_len,
                        )
                        save_images(
                            flatten_batch_frames(recon_key_vis[i:i + 1].cpu()),
                            os.path.join(key_dir, f"recon_key_snr_{snr}.png"),
                            nrow=model_core.num_keyframes,
                        )

            saved_scenes.update(scene_to_index.keys())

    if model_core.use_keyframes:
        for scene, snr_records in scene_key_records.items():
            for snr, records in snr_records.items():
                json_name = f"keyframes_quant_snr_{snr}.json" if use_quant else f"keyframes_snr_{snr}.json"
                save_json(
                    records,
                    os.path.join(save_key_dir, scene, json_name),
                )

    for scene in sorted(scene_psnr_dict):
        msg = " | ".join(
            (
                f"PSNR@{snr}={np.mean(scene_psnr_dict[scene][snr]):.2f} dB, "
                f"MS-SSIM@{snr}={np.mean(scene_ms_ssim_dict[scene][snr]):.4f}, "
                f"LPIPS@{snr}={np.mean(scene_lpips_dict[scene][snr]):.4f}"
            )
            for snr in snr_test
        )
        print(f"[{scene}] {msg}")
    print("=" * 50)

    avg_psnr_dict = {snr: float(np.mean(values)) for snr, values in psnr_dict.items()}
    avg_ms_ssim_dict = {snr: float(np.mean(values)) for snr, values in ms_ssim_dict.items()}
    avg_lpips_dict = {snr: float(np.mean(values)) for snr, values in lpips_dict.items()}
    avg_fid_dict = {snr: float(fid_metrics[snr].compute().item()) for snr in snr_test}
    if model_core.use_keyframes:
        avg_key_psnr_dict = {snr: float(np.mean(values)) for snr, values in key_psnr_dict.items()}
        avg_selected_score_dict = {snr: float(np.mean(values)) for snr, values in selected_score_dict.items()}

    result_rows = []
    for snr in snr_test:
        row = {
            "snr": snr,
            "psnr_db": avg_psnr_dict[snr],
            "ms_ssim": avg_ms_ssim_dict[snr],
            "lpips": avg_lpips_dict[snr],
            "fid": avg_fid_dict[snr],
        }
        if model_core.use_keyframes:
            row["key_psnr_db"] = avg_key_psnr_dict[snr]
            row["selected_score"] = avg_selected_score_dict[snr]
        result_rows.append(row)

    scene_rows = []
    for scene in sorted(scene_psnr_dict):
        for snr in snr_test:
            scene_rows.append({
                "scene": scene,
                "snr": snr,
                "psnr_db": float(np.mean(scene_psnr_dict[scene][snr])),
                "ms_ssim": float(np.mean(scene_ms_ssim_dict[scene][snr])),
                "lpips": float(np.mean(scene_lpips_dict[scene][snr])),
            })

    model_info = {
        "dataset": dataset,
        "checkpoint": ckpt_path,
        "use_quant": use_quant,
        "use_keyframes": model_core.use_keyframes,
        "clip_len": model_core.clip_len,
        "channel_dim": model_core.SE.channel_dim,
        "channel": model_core.CH.channel,
        "snr_test": list(snr_test),
        "params": {
            "total": int(total_p),
            "trainable": int(trainable_p),
            "semantic_encoder": int(se_p),
            "semantic_decoder": int(sd_p),
        },
        "compute_cost": {
            "input_shape": input_shape,
            "thop_params": float(thop_params),
            "macs": float(macs),
            "flops": float(2 * macs),
        },
        "metrics": result_rows,
        "scene_metrics": scene_rows,
        "overall": {
            "psnr_db": float(np.mean(list(avg_psnr_dict.values()))),
            "ms_ssim": float(np.mean(list(avg_ms_ssim_dict.values()))),
            "lpips": float(np.mean(list(avg_lpips_dict.values()))),
            "fid": float(np.mean(list(avg_fid_dict.values()))),
        },
    }
    if model_core.use_keyframes:
        model_info["num_keyframes"] = model_core.num_keyframes
        model_info["keyframe_ratio"] = f"{model_core.num_keyframes}/{model_core.clip_len}"
        model_info["params"]["keyframe_selector"] = int(selector_p)
        model_info["params"]["frame_interpolator"] = int(interpolator_p)
        model_info["overall"]["key_psnr_db"] = float(np.mean(list(avg_key_psnr_dict.values())))
        model_info["overall"]["selected_score"] = float(np.mean(list(avg_selected_score_dict.values())))

    for snr in snr_test:
        print(f"Average PSNR on {dataset} val set @ SNR={snr}: {avg_psnr_dict[snr]:.2f} dB")
        print(f"Average MS-SSIM on {dataset} val set @ SNR={snr}: {avg_ms_ssim_dict[snr]:.4f}")
        print(f"Average LPIPS on {dataset} val set @ SNR={snr}: {avg_lpips_dict[snr]:.4f}")
        print(f"FID on {dataset} val set @ SNR={snr}: {avg_fid_dict[snr]:.4f}")
        if model_core.use_keyframes:
            print(f"Average Key PSNR on {dataset} val set @ SNR={snr}: {avg_key_psnr_dict[snr]:.2f} dB")
            print(f"Average selected score @ SNR={snr}: {avg_selected_score_dict[snr]:.4f}")

    print("=" * 50)
    print(f"Average PSNR over all SNRs: {np.mean(list(avg_psnr_dict.values())):.2f} dB")
    print(f"Average MS-SSIM over all SNRs: {np.mean(list(avg_ms_ssim_dict.values())):.4f}")
    print(f"Average LPIPS over all SNRs: {np.mean(list(avg_lpips_dict.values())):.4f}")
    print(f"Average FID over all SNRs: {np.mean(list(avg_fid_dict.values())):.4f}")
    if model_core.use_keyframes:
        print(f"Average Key PSNR over all SNRs: {np.mean(list(avg_key_psnr_dict.values())):.2f} dB")
        print(f"Average selected score over all SNRs: {np.mean(list(avg_selected_score_dict.values())):.4f}")
    print("=" * 50)

    fvd_csv = os.path.join(exp_dir, "test_fvd_results.csv")
    fvd_json = os.path.join(exp_dir, "test_fvd_results.json")
    if os.path.exists(fvd_csv):
        fvd_rows = load_csv(fvd_csv)
        fvd_by_snr = {int(float(row["snr"])): float(row["fvd"]) for row in fvd_rows}
        for row in result_rows:
            row["fvd"] = fvd_by_snr[int(row["snr"])]
        with open(fvd_json, "r", encoding="utf-8") as f:
            fvd_info = json.load(f)
        model_info["overall"]["fvd"] = float(fvd_info["overall"]["fvd"])
        os.remove(fvd_csv)
        os.remove(fvd_json)
        print(f"Merged FVD results into {os.path.join(exp_dir, 'test_results.csv')} and {os.path.join(exp_dir, 'test_results.json')}.")

    save_csv(result_rows, os.path.join(exp_dir, "test_results.csv"))
    save_csv(scene_rows, os.path.join(exp_dir, "test_scene_results.csv"))
    save_json(model_info, os.path.join(exp_dir, "test_results.json"))
    print(f"Saved test results to {os.path.join(exp_dir, 'test_results.csv')} and {os.path.join(exp_dir, 'test_results.json')}.")


def main():
    args = parse_args()
    set_seed(args.seed)

    snr_test = tuple(args.snr_test)
    input_shape = (1, args.clip_len, 3, 224, 224)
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

    infer(
        model,
        test_loader,
        snr_test=snr_test,
        exp_dir=args.exp_dir,
        use_quant=args.use_quant,
        dataset=args.dataset,
        input_shape=input_shape,
        device=device,
    )


if __name__ == "__main__":
    main()
