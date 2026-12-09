import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class ResidualUNet(nn.Module):
    def __init__(self, in_channels=10, out_channels=3, width=32):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, width)
        self.down1 = nn.Conv2d(width, width * 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc2 = ConvBlock(width * 2, width * 2)
        self.down2 = nn.Conv2d(width * 2, width * 4, kernel_size=3, stride=2, padding=1, bias=False)
        self.mid = ConvBlock(width * 4, width * 4)
        self.dec2 = ConvBlock(width * 4 + width * 2, width * 2)
        self.dec1 = ConvBlock(width * 2 + width, width)
        self.out = nn.Conv2d(width, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(self.down1(x1))
        x3 = self.mid(self.down2(x2))

        x = F.interpolate(x3, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.dec2(torch.cat([x, x2], dim=1))
        x = F.interpolate(x, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.dec1(torch.cat([x, x1], dim=1))
        return self.out(x)


class FrameInterpolator(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.refiner = ResidualUNet(width=width)
        self.use_fp16_inference = False

    def _segment_inputs(self, left_frame, right_frame, num_missing):
        alphas = torch.arange(
            1,
            num_missing + 1,
            device=left_frame.device,
            dtype=left_frame.dtype,
        ).view(-1, 1, 1, 1) / (num_missing + 1)
        left_batch = left_frame.expand(num_missing, -1, -1, -1)
        right_batch = right_frame.expand(num_missing, -1, -1, -1)
        alpha_map = alphas.expand(-1, 1, left_frame.shape[-2], left_frame.shape[-1])
        base = (1 - alphas) * left_batch + alphas * right_batch
        refine_input = torch.cat(
            [left_batch, right_batch, torch.abs(right_batch - left_batch), alpha_map],
            dim=1,
        )
        return base, refine_input

    def interpolate_segment(self, left_frame, right_frame, num_missing):
        base, refine_input = self._segment_inputs(left_frame, right_frame, num_missing)
        return base + self.refiner(refine_input)

    def forward(self, keyframes, indices, clip_len):
        batch_size, num_keyframes, channels, height, width = keyframes.shape
        clip = keyframes.new_zeros(batch_size, clip_len, channels, height, width)

        refine_bases = []
        refine_inputs = []
        segments = []
        use_fp16 = self.use_fp16_inference and keyframes.is_cuda
        if use_fp16:
            batch_indices = torch.arange(batch_size, device=keyframes.device).unsqueeze(1)
            clip[batch_indices, indices] = keyframes

        for batch_idx in range(batch_size):
            if not use_fp16:
                clip[batch_idx, indices[batch_idx]] = keyframes[batch_idx]

            for key_idx in range(num_keyframes - 1):
                left_pos = int(indices[batch_idx, key_idx].item())
                right_pos = int(indices[batch_idx, key_idx + 1].item())
                num_missing = right_pos - left_pos - 1
                if num_missing <= 0:
                    continue

                left_frame = keyframes[batch_idx, key_idx:key_idx + 1]
                right_frame = keyframes[batch_idx, key_idx + 1:key_idx + 2]
                if use_fp16:
                    base, refine_input = self._segment_inputs(left_frame, right_frame, num_missing)
                    refine_bases.append(base)
                    refine_inputs.append(refine_input)
                    segments.append((batch_idx, left_pos + 1, right_pos))
                else:
                    middle = self.interpolate_segment(left_frame, right_frame, num_missing)
                    clip[batch_idx, left_pos + 1:right_pos] = middle

        if refine_inputs:
            refine_input = torch.cat(refine_inputs, dim=0)
            with torch.autocast("cuda", dtype=torch.float16):
                residual = self.refiner(refine_input)
            middle = torch.cat(refine_bases, dim=0) + residual
            offset = 0
            for batch_idx, start, end in segments:
                next_offset = offset + end - start
                clip[batch_idx, start:end] = middle[offset:next_offset]
                offset = next_offset

        return clip
