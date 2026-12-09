from torch.utils.data import Dataset
from torchvision.transforms import transforms
from PIL import Image
import os
import torch

from utils.constants import IMAGENET_MEAN, IMAGENET_STD


def _list_frame_files(frame_dir):
    frame_files = []
    for filename in os.listdir(frame_dir):
        if filename.lower().endswith(".jpg"):
            frame_files.append(os.path.join(frame_dir, filename))
    return sorted(frame_files)


def _discover_video_dirs(split_dir):
    video_dirs = []
    for current_root, _, filenames in os.walk(split_dir):
        if any(name.lower().endswith(".jpg") for name in filenames):
            video_dirs.append(current_root)
    return sorted(video_dirs)


class ViratDataset(Dataset):
    """Build video clips from extracted frames and return tensors shaped [T, 3, H, W]."""

    def __init__(
        self,
        root="./data/virat",
        train=True,
        clip_len=8,
        frame_stride=1,
        clip_step=None,
        num_videos=None,
        num_samples=None,
        image_size=224,
        pad_short_video=True,
        split=None,
    ):
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        self.clip_len = clip_len
        self.frame_stride = frame_stride
        self.clip_step = clip_step if clip_step is not None else clip_len * frame_stride
        self.pad_short_video = pad_short_video

        split_dir = os.path.join(root, split or ("train" if train else "val"))
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Video frame split directory not found: {split_dir}")

        video_dirs = _discover_video_dirs(split_dir)
        if num_videos is not None:
            video_dirs = video_dirs[:num_videos]

        self.video_infos = []
        self.samples = []
        required_span = 1 + (clip_len - 1) * frame_stride

        for video_dir in video_dirs:
            frame_paths = _list_frame_files(video_dir)
            if not frame_paths:
                continue

            video_idx = len(self.video_infos)

            scene = os.path.relpath(os.path.dirname(video_dir), split_dir)
            video_name = os.path.basename(video_dir)

            self.video_infos.append({
                "video_dir": video_dir,
                "frame_paths": frame_paths,
                "scene": scene,
                "video_name": video_name,
            })

            if len(frame_paths) < required_span:
                if pad_short_video:
                    self.samples.append((video_idx, 0))
                continue

            last_start = len(frame_paths) - required_span
            starts = list(range(0, last_start + 1, self.clip_step))
            if not starts or starts[-1] != last_start:
                starts.append(last_start)

            self.samples.extend((video_idx, start) for start in starts)

        if num_samples is not None:
            self.samples = self.samples[:num_samples]

        if not self.samples:
            raise RuntimeError(f"No video clips found under: {split_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_idx, start = self.samples[idx]
        frame_paths = self.video_infos[video_idx]["frame_paths"]

        frame_indices = []
        for offset in range(self.clip_len):
            frame_idx = start + offset * self.frame_stride
            if self.pad_short_video:
                frame_idx = min(frame_idx, len(frame_paths) - 1)
            frame_indices.append(frame_idx)

        frames = []
        for frame_idx in frame_indices:
            frame_path = frame_paths[frame_idx]
            with Image.open(frame_path) as img:
                frames.append(self.transform(img.convert("RGB")))

        clip = torch.stack(frames, dim=0)

        meta = {
            "scene": self.video_infos[video_idx]["scene"],
            "video_name": self.video_infos[video_idx]["video_name"],
            "start": start,
        }

        return clip, meta
