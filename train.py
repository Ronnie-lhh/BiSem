import argparse
import os
from datetime import datetime

import numpy as np
import torch
import torch.distributed as dist
import torch.optim.lr_scheduler as lr_scheduler
import wandb
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from models import SemanticCommunication
from models.keyframe_selector import build_selector_targets
from utils.common import (
    distributed_mean,
    flatten_batch_frames,
    is_main_process,
    set_seed,
    unwrap_model,
)
from utils.config import parse_args_with_config, save_config
from utils.constants import IMAGENET_MEAN, IMAGENET_STD
from utils.io import save_images, save_json
from utils.metrics import psnr


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", type=str, default="VIRAT")
    parser.add_argument("--clip-len", type=int, default=16)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--clip-step", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--loss", choices=["l1", "mse"], default="l1")
    parser.add_argument("--snr-mode", choices=["fixed", "random"], default="random")
    parser.add_argument("--snr-train", type=int, default=10)
    parser.add_argument("--snr-range", type=int, nargs=2, default=[0, 25])
    parser.add_argument("--snr-eval", type=int, nargs="+", default=[0, 5, 10, 15, 20, 25])
    parser.add_argument("--use-keyframes", action="store_true")
    parser.add_argument("--num-keyframes", type=int, default=4)
    parser.add_argument("--channel-dim", type=int, default=768)
    parser.add_argument("--exp-dir", type=str, default=None)
    parser.add_argument("--wandb-prj", type=str, default="Semantic-ViT-Keyframe")
    parser.add_argument("--wandb-run", type=str, default=None)
    parser.add_argument("--device-ids", type=int, nargs="+", default=None)
    parser.add_argument("--ddp-train", action="store_true")
    parser.add_argument("--channel", choices=["awgn", "rayleigh", "rician"], default="awgn")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--use-quant", action="store_true")
    parser.add_argument("--a-mode", choices=["int8", "b1.58", "b1"], default="int8")
    parser.add_argument("--w-mode", choices=["b1.58", "b1"], default="b1.58")
    parser.add_argument("--train-stage", choices=["joint", "codec", "keyframe", "finetune"], default="joint")
    return parse_args_with_config(parser)


def evaluate(model, val_loader, selector_criterion, snr_eval=(0, 5, 10, 15, 20, 25)):
    model.eval()
    model_core = unwrap_model(model)
    device = next(model.parameters()).device

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    full_psnr = {snr: [] for snr in snr_eval}
    if model_core.use_keyframes:
        key_psnr = {snr: [] for snr in snr_eval}
        selector_loss = {snr: [] for snr in snr_eval}
        selected_score = {snr: [] for snr in snr_eval}

    with torch.no_grad():
        for x, _ in val_loader:
            x = x.to(device, non_blocking=True)
            if model_core.use_keyframes:
                selector_targets = build_selector_targets(x)

            for snr in snr_eval:
                output = model(x, snr, True)

                recon_full_vis = (flatten_batch_frames(output["recon_full"]) * std + mean).clamp(0, 1)
                input_vis = (flatten_batch_frames(x) * std + mean).clamp(0, 1)
                full_psnr[snr].append(psnr(input_vis, recon_full_vis))
                if model_core.use_keyframes:
                    recon_key_vis = (flatten_batch_frames(output["recon_key"]) * std + mean).clamp(0, 1)
                    target_key_vis = (flatten_batch_frames(output["target_key"]) * std + mean).clamp(0, 1)
                    key_psnr[snr].append(psnr(target_key_vis, recon_key_vis))
                    selector_loss[snr].append(selector_criterion(output["scores"], selector_targets).item())
                    selected_score[snr].append(
                        torch.gather(output["scores"], 1, output["indices"]).mean().item()
                    )

    stats = {
        "full_psnr": {
            snr: distributed_mean(values, device)
            for snr, values in full_psnr.items()
        }
    }
    stats["full_psnr_mean"] = float(np.mean(list(stats["full_psnr"].values())))
    if model_core.use_keyframes:
        stats["key_psnr"] = {snr: distributed_mean(values, device) for snr, values in key_psnr.items()}
        stats["selector_loss"] = {snr: distributed_mean(values, device) for snr, values in selector_loss.items()}
        stats["selected_score"] = {snr: distributed_mean(values, device) for snr, values in selected_score.items()}
        stats["key_psnr_mean"] = float(np.mean(list(stats["key_psnr"].values())))
        stats["selector_loss_mean"] = float(np.mean(list(stats["selector_loss"].values())))
        stats["selected_score_mean"] = float(np.mean(list(stats["selected_score"].values())))

    model.train()
    return stats


def train(model, train_loader, val_loader, *,
          epochs=300, lr=2e-4, weight_decay=0.01, loss="l1",
          snr_train=10, snr_mode="fixed", snr_range=None,
          snr_eval=(0, 5, 10, 15, 20, 25),
          exp_dir="outputs/exp-xxx",
          use_wandb=True,
          use_quant=False,
          train_stage="joint"):
    main_process = is_main_process()
    loss_weights = {
        "codec": (1.0, 0.0, 0.0),
        "keyframe": (1.0, 0.0, 0.1),
        "finetune": (1.0, 0.1, 0.05),
        # "joint": (1.0, 0.2, 0.1),
        "joint": (1.0, 0.5, 0.1),
    }[train_stage]
    full_loss_weight, key_loss_weight, selector_loss_weight = loss_weights
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    save_img_dir = os.path.join(exp_dir, "train_images")
    if main_process:
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(save_img_dir, exist_ok=True)

    if loss == "l1":
        recon_criterion = torch.nn.L1Loss()
    else:
        recon_criterion = torch.nn.MSELoss()
    selector_criterion = torch.nn.MSELoss()

    model_core = unwrap_model(model)

    if train_stage == "finetune":
        keyframe_params = list(model_core.KFS.parameters()) + list(model_core.VFI.parameters())
        codec_params = list(model_core.SE.parameters()) + list(model_core.SD.parameters())
        optimizer = torch.optim.AdamW(
            keyframe_params + codec_params,
            lr=lr,
            weight_decay=weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            [param for param in model.parameters() if param.requires_grad],
            lr=lr,
            weight_decay=weight_decay,
        )
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    if use_wandb:
        wandb.watch(model_core, log="gradients", log_freq=100)

    if use_quant and main_process:
        quant_path = os.path.join(exp_dir, "quant_layers.json")
        save_json(model_core.quant_replacement_info(), quant_path)
        print(f"[Quant] Replacement details saved to {quant_path}")

    if model_core.use_keyframes:
        train_key_dir = os.path.join(exp_dir, "train_keyframes")
        if main_process:
            os.makedirs(train_key_dir, exist_ok=True)
    best_psnr = -float("inf")
    device = next(model.parameters()).device

    for epoch in range(epochs):
        if isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)
        model.train()
        if train_stage == "keyframe":
            model_core.SE.eval()
            model_core.SD.eval()
        total_losses = []
        full_losses = []
        snr_values = []
        if model_core.use_keyframes:
            key_losses = []
            selector_losses = []
            selected_scores = []
        last_batch = None

        for batch_idx, (x, meta) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            if model_core.use_keyframes:
                selector_targets = build_selector_targets(x)

            if snr_mode == "random":
                snr = int(np.random.randint(snr_range[0], snr_range[1] + 1))
            else:
                snr = int(snr_train)

            output = model(x, snr, True)
            loss_full = recon_criterion(output["recon_full"], x)
            loss_total = full_loss_weight * loss_full
            if model_core.use_keyframes:
                loss_key = recon_criterion(output["recon_key"], output["target_key"])
                loss_selector = selector_criterion(output["scores"], selector_targets)
                loss_total = loss_total + key_loss_weight * loss_key + selector_loss_weight * loss_selector

            optimizer.zero_grad()
            loss_total.backward()
            optimizer.step()

            total_losses.append(loss_total.item())
            full_losses.append(loss_full.item())
            snr_values.append(snr)
            if model_core.use_keyframes:
                key_losses.append(loss_key.item())
                selector_losses.append(loss_selector.item())
                selected_scores.append(torch.gather(output["scores"], 1, output["indices"]).mean().item())
            if main_process:
                last_batch = {
                    "x": x.detach().cpu(),
                    "recon_full": output["recon_full"].detach().cpu(),
                    "meta": meta,
                    "snr": snr,
                    "batch_idx": batch_idx,
                }
                if model_core.use_keyframes:
                    last_batch["target_key"] = output["target_key"].detach().cpu()
                    last_batch["recon_key"] = output["recon_key"].detach().cpu()
                    last_batch["scores"] = output["scores"].detach().cpu()
                    last_batch["indices"] = output["indices"].detach().cpu()
                    last_batch["rx_indices"] = output["rx_indices"].detach().cpu()

            if use_wandb:
                global_step = epoch * len(train_loader) + batch_idx
                log_data = {
                    "train/loss_total": loss_total.item(),
                    "train/loss_full": loss_full.item(),
                    "train/lr": optimizer.param_groups[0]["lr"],
                    "train/snr": snr,
                    "train/epoch": epoch + 1,
                }
                if model_core.use_keyframes:
                    log_data["train/loss_key"] = loss_key.item()
                    log_data["train/loss_selector"] = loss_selector.item()
                    log_data["train/selected_score"] = selected_scores[-1]
                wandb.log(log_data, step=global_step)

        scheduler.step()

        train_total = distributed_mean(total_losses, device)
        train_full = distributed_mean(full_losses, device)
        avg_snr = distributed_mean(snr_values, device)
        val_stats = evaluate(model, val_loader, selector_criterion, snr_eval=snr_eval)

        if model_core.use_keyframes:
            train_key = distributed_mean(key_losses, device)
            train_selector = distributed_mean(selector_losses, device)
            avg_selected = distributed_mean(selected_scores, device)

        if main_process:
            if model_core.use_keyframes:
                print(
                    f"epoch [{epoch + 1}/{epochs}] "
                    f"loss={train_total:.6f} full={train_full:.6f} key={train_key:.6f} "
                    f"selector={train_selector:.6f} avg_snr={avg_snr:.2f} "
                    f"val_psnr={val_stats['full_psnr_mean']:.2f} key_psnr={val_stats['key_psnr_mean']:.2f} "
                    f"selected_score={avg_selected:.4f}"
                )
            else:
                print(
                    f"epoch [{epoch + 1}/{epochs}] "
                    f"loss={train_total:.6f} full={train_full:.6f} "
                    f"avg_snr={avg_snr:.2f} val_psnr={val_stats['full_psnr_mean']:.2f}"
                )
            print(" | ".join(f"PSNR@{snr}={val_stats['full_psnr'][snr]:.2f} dB" for snr in snr_eval))

        if use_wandb:
            step = (epoch + 1) * len(train_loader)
            log_data = {
                "train/avg_loss_total": train_total,
                "train/avg_loss_full": train_full,
                "train/avg_snr": avg_snr,
                "val/full_psnr": val_stats["full_psnr_mean"],
            }
            if model_core.use_keyframes:
                log_data["train/avg_loss_key"] = train_key
                log_data["train/avg_loss_selector"] = train_selector
                log_data["train/avg_selected_score"] = avg_selected
                log_data["val/key_psnr"] = val_stats["key_psnr_mean"]
                log_data["val/selector_loss"] = val_stats["selector_loss_mean"]
                log_data["val/selected_score"] = val_stats["selected_score_mean"]
            wandb.log(log_data, step=step)

            if (epoch + 1) % 5 == 0 and last_batch is not None:
                raw = flatten_batch_frames(last_batch["x"])[:12]
                rec = flatten_batch_frames(last_batch["recon_full"])[:12]

                mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
                std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
                raw_vis = (raw * std + mean).clamp(0, 1)
                rec_vis = (rec * std + mean).clamp(0, 1)

                image_log = {
                    "images/raw": [wandb.Image(img) for img in raw_vis],
                    "images/recon": [wandb.Image(img) for img in rec_vis],
                }
                if model_core.use_keyframes:
                    raw_key = flatten_batch_frames(last_batch["target_key"])[:12]
                    rec_key = flatten_batch_frames(last_batch["recon_key"])[:12]
                    raw_key_vis = (raw_key * std + mean).clamp(0, 1)
                    rec_key_vis = (rec_key * std + mean).clamp(0, 1)
                    image_log["images/raw_key"] = [wandb.Image(img) for img in raw_key_vis]
                    image_log["images/recon_key"] = [wandb.Image(img) for img in rec_key_vis]
                wandb.log(image_log, step=step)

                raw_img_name = f"raw_quant_{epoch:03d}.png" if use_quant else f"raw_{epoch:03d}.png"
                rec_img_name = f"rec_quant_{epoch:03d}.png" if use_quant else f"rec_{epoch:03d}.png"
                save_images(rec_vis, os.path.join(save_img_dir, rec_img_name), nrow=4)
                save_images(raw_vis, os.path.join(save_img_dir, raw_img_name), nrow=4)

        if main_process and model_core.use_keyframes and (epoch + 1) % 5 == 0 and last_batch is not None:
            sample_count = min(2, last_batch["x"].shape[0])

            mean = torch.tensor(IMAGENET_MEAN).view(1, 1, 3, 1, 1)
            std = torch.tensor(IMAGENET_STD).view(1, 1, 3, 1, 1)
            raw_full_vis = (last_batch["x"][:sample_count] * std + mean).clamp(0, 1)
            recon_full_vis = (last_batch["recon_full"][:sample_count] * std + mean).clamp(0, 1)
            raw_key_vis = (last_batch["target_key"][:sample_count] * std + mean).clamp(0, 1)
            recon_key_vis = (last_batch["recon_key"][:sample_count] * std + mean).clamp(0, 1)

            raw_full_name = f"raw_full_quant_{epoch:03d}.png" if use_quant else f"raw_full_{epoch:03d}.png"
            recon_full_name = f"recon_full_quant_{epoch:03d}.png" if use_quant else f"recon_full_{epoch:03d}.png"
            raw_key_name = f"raw_key_quant_{epoch:03d}.png" if use_quant else f"raw_key_{epoch:03d}.png"
            recon_key_name = f"recon_key_quant_{epoch:03d}.png" if use_quant else f"recon_key_{epoch:03d}.png"
            json_name = f"keyframes_quant_{epoch:03d}.json" if use_quant else f"keyframes_{epoch:03d}.json"

            save_images(
                flatten_batch_frames(raw_full_vis),
                os.path.join(train_key_dir, raw_full_name),
                nrow=model_core.clip_len,
            )
            save_images(
                flatten_batch_frames(recon_full_vis),
                os.path.join(train_key_dir, recon_full_name),
                nrow=model_core.clip_len,
            )
            save_images(
                flatten_batch_frames(raw_key_vis),
                os.path.join(train_key_dir, raw_key_name),
                nrow=model_core.num_keyframes,
            )
            save_images(
                flatten_batch_frames(recon_key_vis),
                os.path.join(train_key_dir, recon_key_name),
                nrow=model_core.num_keyframes,
            )

            epoch_records = []
            for i in range(sample_count):
                epoch_records.append({
                    "epoch": epoch + 1,
                    "batch": last_batch["batch_idx"],
                    "sample": i,
                    "snr": last_batch["snr"],
                    "scene": last_batch["meta"]["scene"][i],
                    "video_name": last_batch["meta"]["video_name"][i],
                    "start_frame": int(last_batch["meta"]["start"][i]),
                    "frame_scores": last_batch["scores"][i],
                    "keyframe_indices": last_batch["indices"][i],
                    "rx_keyframe_indices": last_batch["rx_indices"][i],
                    "clip_psnr": psnr(raw_full_vis[i], recon_full_vis[i]),
                    "keyframe_psnr": psnr(raw_key_vis[i], recon_key_vis[i]),
                })

            save_json(
                epoch_records,
                os.path.join(train_key_dir, json_name),
            )

        if val_stats["full_psnr_mean"] > best_psnr:
            best_psnr = val_stats["full_psnr_mean"]
            if main_process:
                state = unwrap_model(model).state_dict()
                ckpt_prefix = "sc_vit_quant" if use_quant else "sc_vit"
                ckpt_stage = "" if train_stage == "joint" else f"_{train_stage}"
                ckpt_name = f"{ckpt_prefix}{ckpt_stage}_best.pth"
                ckpt_path = os.path.join(ckpt_dir, ckpt_name)
                torch.save(state, ckpt_path)
                if train_stage == "finetune":
                    legacy_name = f"{ckpt_prefix}_best.pth"
                    torch.save(state, os.path.join(ckpt_dir, legacy_name))
                print(f"[CKPT] New BEST @ epoch {epoch + 1}: val_psnr={best_psnr:.2f} -> saved {ckpt_name}")

                if use_wandb:
                    wandb.log({
                        "val/best_psnr": best_psnr,
                        "val/best_epoch": epoch + 1,
                    }, step=(epoch + 1) * len(train_loader))


def main():
    args = parse_args()

    if args.ddp_train:
        if not torch.cuda.is_available():
            raise RuntimeError("DDP training requires CUDA")
        if "LOCAL_RANK" not in os.environ:
            raise RuntimeError("Use torchrun to launch training with --ddp-train")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        device = torch.device(f"cuda:{local_rank}")
    elif torch.cuda.is_available() and args.device_ids is not None:
        device = torch.device(f"cuda:{args.device_ids[0]}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rank = dist.get_rank() if dist.is_initialized() else 0
    set_seed(args.seed + rank)

    snr_range = tuple(args.snr_range)
    snr_eval = tuple(args.snr_eval)
    clip_step = args.clip_step if args.clip_step is not None else args.clip_len * args.frame_stride
    exp_dir = args.exp_dir or (
        f"outputs/exp-{datetime.now().strftime('%Y%m%d_%H%M%S')}" if is_main_process() else None
    )
    if dist.is_initialized():
        exp_dir_list = [exp_dir]
        dist.broadcast_object_list(exp_dir_list, src=0)
        exp_dir = exp_dir_list[0]

    wandb_run = args.wandb_run or (
        f"Sem-ViT-Quant-{args.dataset}-train" if args.use_quant else f"Sem-ViT-{args.dataset}-train"
    )
    use_keyframes = args.use_keyframes
    if args.train_stage == "codec":
        use_keyframes = False
    elif args.train_stage in ("keyframe", "finetune"):
        use_keyframes = True

    args.exp_dir = exp_dir
    args.clip_step = clip_step
    args.wandb_run = wandb_run
    args.use_keyframes = use_keyframes
    if is_main_process():
        os.makedirs(exp_dir, exist_ok=True)
        save_config(args, os.path.join(exp_dir, "train_config.yml"))
    if dist.is_initialized():
        dist.barrier()

    model = SemanticCommunication(
        enc_ckpt="checkpoints/pretrained/sc_enc/vit_base_patch16_224.safetensors",
        dec_ckpt="checkpoints/pretrained/sc_dec/SD.pth",
        clip_len=args.clip_len,
        num_keyframes=args.num_keyframes,
        use_keyframes=use_keyframes,
        use_quant=args.use_quant,
        a_mode=args.a_mode,
        w_mode=args.w_mode,
        channel_dim=args.channel_dim,
        channel=args.channel,
    )

    if args.train_stage in ("keyframe", "finetune"):
        init_stage = "codec" if args.train_stage == "keyframe" else "keyframe"
        ckpt_prefix = "sc_vit_quant" if args.use_quant else "sc_vit"
        init_ckpt = os.path.join(exp_dir, "checkpoints", f"{ckpt_prefix}_{init_stage}_best.pth")
        checkpoint = torch.load(init_ckpt, map_location="cpu")
        model.load_state_dict(checkpoint, strict=args.train_stage != "keyframe")
        if is_main_process():
            print(f"[Init] Loaded checkpoint from {init_ckpt}")

    if args.train_stage == "keyframe":
        for param in model.SE.parameters():
            param.requires_grad = False
        for param in model.SD.parameters():
            param.requires_grad = False

    if args.dataset == "VIRAT":
        from data import ViratDataset
        train_dataset = ViratDataset(
            root="data/virat",
            train=True,
            clip_len=args.clip_len,
            frame_stride=args.frame_stride,
            clip_step=args.clip_step,
        )
        val_dataset = ViratDataset(
            root="data/virat",
            train=False,
            clip_len=args.clip_len,
            frame_stride=args.frame_stride,
            clip_step=args.clip_step,
        )
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    if is_main_process():
        print("train clips:", len(train_dataset))
        print("val clips:", len(val_dataset))

    if args.ddp_train:
        train_sampler = DistributedSampler(train_dataset, shuffle=True, seed=args.seed)
        val_sampler = DistributedSampler(val_dataset, shuffle=False)
    else:
        train_sampler = None
        val_sampler = None
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    if args.use_wandb and is_main_process():
        wandb.init(
            project=args.wandb_prj,
            name=wandb_run,
            config={
                "seed": args.seed,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "scheduler": "CosineAnnealingLR",
                "optimizer": "AdamW",
                "weight_decay": args.weight_decay,
                "loss": args.loss,
                "snr_mode": args.snr_mode,
                "snr_train": args.snr_train,
                "snr_range": snr_range,
                "snr_eval": snr_eval,
                "dataset": args.dataset,
                "clip_len": args.clip_len,
                "num_keyframes": args.num_keyframes,
                "frame_stride": args.frame_stride,
                "clip_step": clip_step,
                "use_keyframes": use_keyframes,
                "channel_dim": args.channel_dim,
                "enc_model_type": "vit_base_patch16_224",
                "use_quant": args.use_quant,
                "a_mode": args.a_mode,
                "w_mode": args.w_mode,
                "device_ids": args.device_ids,
                "ddp_train": args.ddp_train,
                "channel": args.channel,
                "train_stage": args.train_stage,
            },
        )

    model.to(device)
    if args.ddp_train:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
        )
    elif args.device_ids is not None or torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model, device_ids=args.device_ids)

    train(
        model,
        train_loader,
        val_loader,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        loss=args.loss,
        snr_train=args.snr_train,
        snr_mode=args.snr_mode,
        snr_range=snr_range,
        snr_eval=snr_eval,
        exp_dir=exp_dir,
        use_wandb=args.use_wandb and is_main_process(),
        use_quant=args.use_quant,
        train_stage=args.train_stage,
    )

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    if args.use_wandb and rank == 0:
        wandb.finish()


if __name__ == "__main__":
    main()
