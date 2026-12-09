import argparse
import re
import subprocess
from pathlib import Path
from threading import Event, Thread

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from data import ViratDataset
from models import SemanticCommunication
from utils.common import set_seed
from utils.io import save_csv, save_json


ROOT = Path(__file__).resolve().parents[1]
WARMUP_STEPS = 10
BENCHMARK_STEPS = 100
STAGE_STEPS = 20
POWER_INTERVAL_MS = 20


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate BiSem latency on RTX 5090 or Jetson Orin NX.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--exp-dir", required=True, type=Path)
    parser.add_argument("--device", choices=["rtx5090", "jetson-orin-nx"], required=True)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "virat")
    parser.add_argument("--data", choices=["val", "eval"], default="eval")
    parser.add_argument("--clip-len", type=int, default=16)
    parser.add_argument("--use-keyframes", action="store_true")
    parser.add_argument("--num-keyframes", type=int, default=4)
    parser.add_argument("--channel-dim", type=int, default=64)
    parser.add_argument("--channel", choices=["awgn", "rayleigh", "rician"], default="awgn")
    parser.add_argument("--snr", type=float, default=10)
    parser.add_argument("--use-quant", action="store_true")
    parser.add_argument("--w-mode", choices=["b1", "b1.58"], default="b1")
    parser.add_argument("--use-cuda-kernel", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.use_cuda_kernel and not args.use_quant:
        parser.error("--use-cuda-kernel requires --use-quant")
    return args


class CudaGraphModule(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.graph = None

    def forward(self, x):
        if self.graph is None:
            self.static_input = x.clone()
            stream = torch.cuda.Stream(device=x.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.module(self.static_input)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.static_output = self.module(self.static_input)

        self.static_input.copy_(x)
        self.graph.replay()
        return self.static_output


def load_model(args, device):
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model = SemanticCommunication(
        clip_len=args.clip_len,
        use_keyframes=args.use_keyframes,
        num_keyframes=args.num_keyframes,
        channel_dim=args.channel_dim,
        channel=args.channel,
        use_quant=args.use_quant,
        w_mode=args.w_mode,
    )
    packed = any(name.endswith(".qweight") for name in checkpoint)
    if args.use_cuda_kernel:
        from models.quantization_cuda import pack_bilinear_layers, prepare_cuda_layers

        if packed:
            pack_bilinear_layers(model, empty=True)
    elif packed:
        raise ValueError("A *_cuda.pth checkpoint requires --use-quant --use-cuda-kernel.")

    model.load_state_dict(checkpoint, strict=True)
    del checkpoint
    jetson = args.device == "jetson-orin-nx"
    if args.use_cuda_kernel:
        if not packed:
            pack_bilinear_layers(model)
        prepare_cuda_layers(model, jetson=jetson)
        model.SE = CudaGraphModule(model.SE)
        model.SD = CudaGraphModule(model.SD)

    model.to(device).eval()
    if jetson and args.use_keyframes:
        for stem in model.KFS.frame_encoder:
            stem.block[1] = fuse_conv_bn_eval(stem.block[1], stem.block[2])
            stem.block[2] = nn.Identity()
        model.VFI.use_fp16_inference = True
    return model


class PowerSampler:
    def __init__(self, platform, device):
        self.samples = []
        self.stop_event = Event()
        self.source = "tegrastats_vdd_in" if platform == "jetson-orin-nx" else "nvml_gpu_board"
        self.device = device

    def __enter__(self):
        if self.source == "tegrastats_vdd_in":
            self.process = subprocess.Popen(
                ["tegrastats", "--interval", str(POWER_INTERVAL_MS)],
                stdout=subprocess.PIPE,
                text=True,
            )
            self.thread = Thread(target=self._sample_jetson)
        else:
            import pynvml

            self.nvml = pynvml
            self.nvml.nvmlInit()
            uuid = f"GPU-{torch.cuda.get_device_properties(self.device).uuid}"
            self.handle = self.nvml.nvmlDeviceGetHandleByUUID(uuid)
            self.thread = Thread(target=self._sample_nvml)
        self.thread.start()
        return self

    def _sample_jetson(self):
        for line in self.process.stdout:
            match = re.search(r"\bVDD_IN\s+(\d+(?:\.\d+)?)(?:mW)?/", line)
            if match:
                self.samples.append(float(match.group(1)) / 1000)

    def _sample_nvml(self):
        while not self.stop_event.is_set():
            self.samples.append(self.nvml.nvmlDeviceGetPowerUsage(self.handle) / 1000)
            self.stop_event.wait(POWER_INTERVAL_MS / 1000)

    def __exit__(self, *exc):
        if self.source == "tegrastats_vdd_in":
            self.process.terminate()
            self.process.wait()
            self.thread.join()
            self.process.stdout.close()
        else:
            self.stop_event.set()
            self.thread.join()
            self.nvml.nvmlShutdown()


def time_forward(model, batch, snr, device):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(BENCHMARK_STEPS):
        model(batch, snr)
    end.record()
    end.synchronize()

    latency = begin.elapsed_time(end) / BENCHMARK_STEPS
    return {
        "avg_clip_ms": latency,
        "fps": batch.shape[1] * 1000 / latency,
        "peak_memory_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
    }


def profile_stages(model, batch, snr):
    names = ["SE", "CH", "SD"]
    if model.use_keyframes:
        names = ["KFS", *names, "ICH", "VFI"]
    starts = {name: [] for name in names}
    ends = {name: [] for name in names}

    def record(events):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append(event)

    def before(name):
        def start(module, inputs):
            if name == "SE" and model.use_keyframes:
                # Include keyframe ranking and gathering in the KFS stage.
                record(ends["KFS"])
            record(starts[name])
        return start

    def after(name):
        def finish(module, inputs, output):
            record(ends[name])
        return finish

    hooks = []
    for name in names:
        module = getattr(model, name)
        hooks.append(module.register_forward_pre_hook(before(name)))
        if name != "KFS":
            hooks.append(module.register_forward_hook(after(name)))

    try:
        for _ in range(STAGE_STEPS):
            model(batch, snr)
        torch.cuda.synchronize()
    finally:
        for hook in hooks:
            hook.remove()

    return {
        f"stage_{name.lower()}_ms": sum(a.elapsed_time(b) for a, b in zip(starts[name], ends[name])) / STAGE_STEPS
        for name in names
    }


@torch.inference_mode()
def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.device_id}")
    torch.cuda.set_device(device)
    set_seed(args.seed)

    dataset = ViratDataset(root=args.data_root, split=args.data, clip_len=args.clip_len)
    batch = dataset[0][0].unsqueeze(0).to(device)
    model = load_model(args, device)
    for _ in range(WARMUP_STEPS):
        model(batch, args.snr)
    torch.cuda.synchronize(device)

    with PowerSampler(args.device, device) as power:
        metrics = time_forward(model, batch, args.snr, device)

    metrics.update(profile_stages(model, batch, args.snr))
    paper_stages = ["kfs", "se", "sd", "vfi"] if args.use_keyframes else ["se", "sd"]
    metrics["paper_latency_ms"] = sum(metrics[f"stage_{name}_ms"] for name in paper_stages)
    if not power.samples:
        raise RuntimeError(f"No power samples received from {power.source}.")

    avg_power = sum(power.samples) / len(power.samples)
    metrics.update(
        avg_power_w=avg_power,
        energy_per_frame_mj=avg_power * metrics["paper_latency_ms"] / args.clip_len,
        power_source=power.source,
        power_samples=len(power.samples),
    )

    backend = "torch"
    if args.use_cuda_kernel:
        backend = "hybrid" if args.device == "rtx5090" else "int8mm"
    row = {
        "checkpoint": Path(args.ckpt).name,
        "device": args.device,
        "backend": backend,
        "w_mode": args.w_mode if args.use_quant else "fp32",
        "a_mode": "int8" if args.use_quant else "fp32",
        "cuda_graph": args.use_cuda_kernel,
        "data": args.data,
        "clip_len": args.clip_len,
        "keyframes": args.num_keyframes if args.use_keyframes else args.clip_len,
        "channel": args.channel,
        "channel_dim": args.channel_dim,
        "snr_db": args.snr,
        **metrics,
    }
    name = f"{Path(args.ckpt).stem}_{args.device}_{backend}_{args.data}_{args.channel}_snr{args.snr:g}"
    args.exp_dir.mkdir(parents=True, exist_ok=True)
    save_csv([row], args.exp_dir / f"{name}.csv")
    save_json(row, args.exp_dir / f"{name}.json")
    print(
        f"{args.device} ({backend}) | {metrics['avg_clip_ms']:.2f} ms/clip | "
        f"{metrics['fps']:.2f} FPS | {metrics['peak_memory_mib']:.2f} MiB | "
        f"Paper stage latency: {metrics['paper_latency_ms']:.2f} ms/clip"
    )


if __name__ == "__main__":
    main()
