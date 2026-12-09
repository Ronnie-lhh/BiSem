import math
from pathlib import Path

import cv2
import lpips
import torch
from pytorch_msssim import ms_ssim as _ms_ssim
from torchmetrics.image.fid import FrechetInceptionDistance


def mse(x: torch.Tensor, y: torch.Tensor) -> float:
    """
    x, y: [B,3,H,W] in [0,1]
    return: scalar MSE
    """
    return float(torch.mean((x - y) ** 2).item())


def psnr(x: torch.Tensor, y: torch.Tensor, max_val: float = 1.0) -> float:
    """
    x, y: [B,3,H,W] in [0,1]
    return: scalar PSNR (dB)
    """
    mse_value = mse(x, y)
    if mse_value == 0:
        return float("inf")
    return 10 * math.log10((max_val ** 2) / mse_value)


def ms_ssim(x: torch.Tensor, y: torch.Tensor, data_range: float = 1.0) -> float:
    """
    x, y: [B,3,H,W] in [0, data_range]
    return: scalar MS-SSIM
    """
    return float(_ms_ssim(x, y, data_range=data_range, size_average=True).item())


def build_lpips(net: str = "alex", device: torch.device | str | None = None):
    """
    net: backbone name for LPIPS
    return: initialized LPIPS metric model
    """
    metric = lpips.LPIPS(net=net).eval()
    if device is not None:
        metric = metric.to(device)
    return metric


def lpips_score(x: torch.Tensor, y: torch.Tensor, metric, batch_size: int | None = None) -> float:
    """
    x, y: [B,3,H,W] in [0,1]
    metric: LPIPS model built by build_lpips
    return: scalar LPIPS
    """
    x = (x * 2 - 1).float()
    y = (y * 2 - 1).float()

    with torch.inference_mode():
        if batch_size is None:
            return float(metric(x, y).mean().item())

        scores = []
        for start in range(0, x.shape[0], batch_size):
            scores.append(metric(x[start:start + batch_size], y[start:start + batch_size]))
        return float(torch.cat(scores, dim=0).mean().item())


def frames_to_tensor(frames):
    tensors = []
    for frame in frames:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(frame_rgb).float().permute(2, 0, 1) / 255.0
        tensors.append(tensor)
    return torch.stack(tensors, dim=0)


def crop_same_length(a, b):
    n = min(len(a), len(b))
    return a[:n], b[:n]


def compute_video_metrics(reference_frames, reconstructed_frames, *, lpips_metric=None, metric_batch_size=4, device="cpu"):
    ref, rec = crop_same_length(reference_frames, reconstructed_frames)
    sse = 0.0
    count = 0
    ms_ssim_sum = 0.0
    lpips_sum = 0.0

    for start in range(0, len(ref), metric_batch_size):
        end = min(start + metric_batch_size, len(ref))
        ref_tensor = frames_to_tensor(ref[start:end])
        rec_tensor = frames_to_tensor(rec[start:end])
        diff = ref_tensor - rec_tensor
        weight = end - start

        sse += float((diff * diff).sum().item())
        count += diff.numel()
        ms_ssim_sum += ms_ssim(ref_tensor, rec_tensor) * weight

        if lpips_metric is not None:
            lpips_sum += lpips_score(
                ref_tensor.to(device),
                rec_tensor.to(device),
                lpips_metric,
                batch_size=metric_batch_size,
            ) * weight

    mse_value = sse / count
    values = {
        "frames": len(ref),
        "psnr_db": float("inf") if mse_value == 0 else 10 * math.log10(1.0 / mse_value),
        "ms_ssim": ms_ssim_sum / len(ref),
    }
    if lpips_metric is not None:
        values["lpips"] = lpips_sum / len(ref)
    return values


def build_optional_lpips(enabled, device):
    return build_lpips(device=device) if enabled else None


def payload_stats(bits, num_frames, width, height):
    raw_bytes = num_frames * width * height * 3
    payload_bytes = bits / 8
    return {
        "payload_mb": payload_bytes / 1024 / 1024,
        "bpp": bits / (num_frames * width * height),
        "compression_rate_percent": payload_bytes / raw_bytes * 100,
        "compression_ratio_x": raw_bytes / payload_bytes,
    }


def file_stats(video_path, num_frames, width, height, code_rate=1.0):
    size_bytes = Path(video_path).stat().st_size
    raw_bytes = num_frames * width * height * 3
    payload_bytes = size_bytes / code_rate
    return {
        "source_payload_mb": size_bytes / 1024 / 1024,
        "payload_mb": payload_bytes / 1024 / 1024,
        "bpp": payload_bytes * 8 / (num_frames * width * height),
        "compression_rate_percent": payload_bytes / raw_bytes * 100,
        "compression_ratio_x": raw_bytes / payload_bytes,
    }


def build_fid(device: torch.device | str | None = None):
    """
    return: initialized FID metric
    """
    metric = FrechetInceptionDistance(
        feature=2048,
        normalize=True,
        reset_real_features=True,
    )
    metric.set_dtype(torch.float64)
    if device is not None:
        metric = metric.to(device)
    return metric


def update_fid(x: torch.Tensor, metric, real: bool, batch_size: int = 32):
    """
    x: [B,3,H,W] in [0,1]
    metric: FID metric built by build_fid
    real: whether x belongs to the real distribution
    return: None
    """
    with torch.inference_mode():
        for start in range(0, x.shape[0], batch_size):
            metric.update(x[start:start + batch_size], real=real)
