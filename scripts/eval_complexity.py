import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from models import BiLinear, SemanticCommunication


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate model complexity with PyTorch.")
    parser.add_argument("--torch-ckpt", required=True)
    parser.add_argument("--pack-ckpt")
    parser.add_argument("--exp-dir", required=True)
    parser.add_argument("--clip-len", type=int, default=16)
    parser.add_argument("--use-keyframes", action="store_true")
    parser.add_argument("--num-keyframes", type=int, default=4)
    parser.add_argument("--channel-dim", type=int, default=64)
    parser.add_argument("--channel", choices=["awgn", "rayleigh", "rician"], default="awgn")
    parser.add_argument("--use-quant", action="store_true")
    parser.add_argument("--a-mode", choices=["int8", "b1.58", "b1"], default="int8")
    parser.add_argument("--w-mode", choices=["b1.58", "b1"], default="b1.58")
    parser.add_argument("--device-id", type=int, default=0)
    return parser.parse_args()


def main():
    start_time = time.time()
    args = parse_args()
    device = torch.device(f"cuda:{args.device_id}")
    checkpoint = torch.load(args.torch_ckpt, map_location="cpu", weights_only=True)
    weight_bytes = sum(t.numel() * t.element_size() for t in checkpoint.values())
    stats = {
        "torch_weight_size_mib": weight_bytes / 1024 ** 2,
    }
    packed = None
    if args.pack_ckpt:
        packed = torch.load(args.pack_ckpt, map_location="cpu", weights_only=True)
        packed_bytes = sum(t.numel() * t.element_size() for t in packed.values())
        stats.update({
            "packed_weight_size_mib": packed_bytes / 1024 ** 2,
            "weight_compression_ratio": weight_bytes / packed_bytes,
            "weight_reduction_percent": (1 - packed_bytes / weight_bytes) * 100,
        })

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
    model.load_state_dict(checkpoint, strict=True)
    stats["parameters"] = sum(p.numel() for p in model.parameters())
    model.to(device).eval()
    for module in model.modules():
        if hasattr(module, "fused_attn"):
            module.fused_attn = False
    torch.backends.mha.set_fastpath_enabled(False)

    bilinear_macs = {}

    def count_bilinear(name, module, inputs):
        bilinear_macs[name] += inputs[0].numel() * module.out_features

    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, BiLinear):
            bilinear_macs[name] = 0
            hooks.append(module.register_forward_hook(
                lambda module, inputs, output, name=name: count_bilinear(name, module, inputs)
            ))
    video = torch.randn(1, args.clip_len, 3, 224, 224, device=device)
    counter = FlopCounterMode(display=False)
    torch.cuda.synchronize(device)
    profile_start = time.time()
    with torch.inference_mode(), counter:
        model(video, 10)
    torch.cuda.synchronize(device)
    profile_time = time.time() - profile_start
    for hook in hooks:
        hook.remove()

    w_bits = {"b1.58": 2, "b1": 1}[args.w_mode] if args.use_quant else 32
    a_bits = {"int8": 8, "b1.58": 2, "b1": 1}[args.a_mode] if args.use_quant else 32
    total_flops = counter.get_total_flops()
    qmacs = sum(bilinear_macs.values())
    fp_flops = total_flops - 2 * qmacs
    bops = qmacs * w_bits * a_bits
    ops = bops / 64 + fp_flops
    flop_counts = counter.get_flop_counts()
    optype_cost = {
        str(op): {"macs": flops / 2, "flops": flops}
        for op, flops in flop_counts["Global"].items()
    }
    module_cost = {
        name: {
            "macs": sum(values.values()) / 2,
            "flops": sum(values.values()),
            "optype_cost": {
                str(op): {"macs": flops / 2, "flops": flops}
                for op, flops in values.items()
            },
        }
        for name, values in flop_counts.items()
        if name != "Global"
    }
    bilinear_cost = {
        name: {
            "macs": macs,
            "bops": macs * w_bits * a_bits,
            "ops": macs * w_bits * a_bits / 64,
        }
        for name, macs in bilinear_macs.items()
    }
    component_cost = {}
    for name in ("SE", "SD", "KFS", "VFI"):
        module_name = f"{model.__class__.__name__}.{name}"
        if module_name not in module_cost:
            continue
        macs = module_cost[module_name]["macs"]
        quant_macs = sum(
            value for module, value in bilinear_macs.items()
            if module == name or module.startswith(f"{name}.")
        )
        fp_macs = macs - quant_macs
        component_bops = quant_macs * w_bits * a_bits
        parameters = sum(p.numel() for p in getattr(model, name).parameters())
        torch_bytes = sum(
            tensor.numel() * tensor.element_size()
            for key, tensor in checkpoint.items()
            if key.startswith(f"{name}.")
        )
        component_cost[name] = {
            "parameters": parameters,
            "parameter_percent": parameters / stats["parameters"] * 100,
            "torch_weight_size_mib": torch_bytes / 1024 ** 2,
            "torch_weight_percent": torch_bytes / weight_bytes * 100,
            "macs": macs,
            "quant_macs": quant_macs,
            "fp_macs": fp_macs,
            "bops": component_bops,
            "flops": 2 * fp_macs,
            "ops": component_bops / 64 + 2 * fp_macs,
        }
        if packed:
            component_packed_bytes = sum(
                tensor.numel() * tensor.element_size()
                for key, tensor in packed.items()
                if key.startswith(f"{name}.")
            )
            component_cost[name].update({
                "packed_weight_size_mib": component_packed_bytes / 1024 ** 2,
                "packed_weight_percent": component_packed_bytes / packed_bytes * 100,
                "weight_compression_ratio": torch_bytes / component_packed_bytes,
            })
    total = {
        "macs": total_flops / 2,
        "total_macs": total_flops / 2,
        "quant_macs": qmacs,
        "fp_macs": fp_flops / 2,
        "bops": bops,
        "total_bops": bops,
        "flops": fp_flops,
        "ops": ops,
        "profile_time_seconds": profile_time,
        **stats,
    }
    print(f"[Formula] BOPs = Quantized MACs x W-bits x A-bits = {bops:,.0f}")
    print(f"[Formula] FLOPs = 2 x FP32 MACs = {fp_flops:,.0f}")
    print(f"[Formula] OPs = BOPs / 64 + FLOPs = {ops:,.0f}")
    print("==== Complexity ====")
    for key, value in total.items():
        print(f"{key:>26s}: {value:,.6f}" if isinstance(value, float) else f"{key:>26s}: {value:,}")
    print("==== Breakdown by op_type ====")
    for name, values in optype_cost.items():
        print(f"{name:>26s}: MACs={values['macs']:,.0f}, FLOPs={values['flops']:,.0f}")
    print("==== Breakdown by component ====")
    for name, values in component_cost.items():
        size = values.get("packed_weight_size_mib", values["torch_weight_size_mib"])
        print(
            f"{name:>26s}: Params={values['parameters']:,}, Size={size:.2f} MiB, "
            f"BOPs={values['bops']:,.0f}, FLOPs={values['flops']:,.0f}, "
            f"OPs={values['ops']:,.0f}"
        )

    parts = [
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
    output_path = Path(args.exp_dir) / f"{'_'.join([*parts, 'complexity'])}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "method": "torch_flop_counter",
        "torch_ckpt": args.torch_ckpt,
        "pack_ckpt": args.pack_ckpt,
        "precision": {
            "use_quant": args.use_quant,
            "w_mode": args.w_mode if args.use_quant else "fp32",
            "a_mode": args.a_mode if args.use_quant else "fp32",
            "w_bits": w_bits,
            "a_bits": a_bits,
        },
        "total_cost": total,
        "component_cost": component_cost,
        "optype_cost": optype_cost,
        "module_cost": module_cost,
        "bilinear_cost": bilinear_cost,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"[OK] Saved JSON -> {output_path}")
    print(f"\nTotal evaluation time: {time.time() - start_time:.2f} seconds")


if __name__ == "__main__":
    main()
