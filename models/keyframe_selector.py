import torch
import torch.nn as nn
import torch.nn.functional as F


def gather_frames(frames, indices):
    gather_index = indices[:, :, None, None, None].expand(-1, -1, *frames.shape[2:])
    return torch.gather(frames, 1, gather_index)


def select_topk_frames(scores, num_keyframes):
    batch_size, clip_len = scores.shape
    first = torch.zeros(batch_size, 1, dtype=torch.long, device=scores.device)
    last = torch.full((batch_size, 1), clip_len - 1, dtype=torch.long, device=scores.device)

    if num_keyframes == 2:
        return torch.cat([first, last], dim=1)

    middle_scores = scores[:, 1:-1]
    middle_idx = torch.topk(middle_scores, k=num_keyframes - 2, dim=1).indices + 1
    indices = torch.cat([first, middle_idx, last], dim=1)
    return torch.sort(indices, dim=1).values


def select_keyframes(selector, frames, num_keyframes):
    scores = selector(frames)
    indices = select_topk_frames(scores, num_keyframes)
    keyframes = gather_frames(frames, indices)
    return scores, indices, keyframes


def build_selector_targets(frames):
    diff = (frames[:, 1:] - frames[:, :-1]).abs().mean(dim=(2, 3, 4))
    scores = frames.new_zeros(frames.shape[0], frames.shape[1])
    scores[:, 0] = 1.0
    scores[:, -1] = 1.0
    scores[:, 1:] += diff
    scores[:, :-1] += diff
    return scores / scores.amax(dim=1, keepdim=True)


class StemBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, groups=in_channels, bias=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class KeyframeSelector(nn.Module):
    def __init__(self, clip_len=8, image_size=96, embed_dim=256, num_heads=4):
        super().__init__()
        self.image_size = image_size
        self.frame_encoder = nn.Sequential(
            StemBlock(3, 64),
            StemBlock(64, 128),
            StemBlock(128, embed_dim),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.pos_embed = nn.Parameter(torch.zeros(1, clip_len, embed_dim))
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.score_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1),
        )

    def encode_frames(self, x):
        batch_size, clip_len, channels, height, width = x.shape
        x = x.reshape(batch_size * clip_len, channels, height, width)
        x = F.interpolate(
            x,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
        x = self.frame_encoder(x)
        x = self.pool(x).flatten(1)
        return x.reshape(batch_size, clip_len, -1)

    def forward(self, x):
        features = self.encode_frames(x)
        features = features + self.pos_embed[:, :features.shape[1]]

        attn_out, _ = self.attn(features, features, features, need_weights=False)
        features = self.norm1(features + attn_out)
        features = self.norm2(features + self.ffn(features))

        return torch.sigmoid(self.score_head(features).squeeze(-1))
