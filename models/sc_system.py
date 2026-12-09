import torch
import torch.nn as nn

from .sc_channel import IndexChannel, SemanticChannel
from .sc_decoder import SemanticDecoder
from .sc_encoder import SemanticEncoder
from .frame_interpolator import FrameInterpolator
from .keyframe_selector import KeyframeSelector, select_keyframes


class SemanticCommunication(nn.Module):
    def __init__(self,
                 enc_ckpt=None,
                 dec_ckpt=None,
                 enc_model="vit_base_patch16_224",
                 clip_len=8,
                 num_keyframes=4,
                 use_keyframes=False,
                 use_quant=False,
                 a_mode="int8",
                 w_mode="b1.58",
                 channel_dim=768,
                 channel="awgn"):
        super().__init__()
        self.clip_len = clip_len
        self.num_keyframes = num_keyframes
        self.use_keyframes = use_keyframes
        self.use_quant = use_quant
        self.a_mode = a_mode
        self.w_mode = w_mode
        if self.use_keyframes:
            selector_image_size = 96
            selector_dim = 256
            selector_heads = 4
            interpolator_width = 32
            self.KFS = KeyframeSelector(clip_len=clip_len, image_size=selector_image_size, embed_dim=selector_dim, num_heads=selector_heads)
            self.VFI = FrameInterpolator(width=interpolator_width)
            self.ICH = IndexChannel(channel=channel)
        self.SE = SemanticEncoder(pretrained=False, model_type=enc_model, enc_ckpt=enc_ckpt, use_quant=use_quant, channel_dim=channel_dim, a_mode=a_mode, w_mode=w_mode)
        self.CH = SemanticChannel(channel=channel)
        self.SD = SemanticDecoder(dec_ckpt=dec_ckpt, use_quant=use_quant, channel_dim=channel_dim, a_mode=a_mode, w_mode=w_mode)
        self.quant_layers = self.SE.quant_layers + self.SD.quant_layers

    def quant_replacement_info(self):
        scope_counts = {}
        category_counts = {}
        for layer in self.quant_layers:
            scope_counts[layer["scope"]] = scope_counts.get(layer["scope"], 0) + 1
            category_counts[layer["category"]] = category_counts.get(layer["category"], 0) + 1

        return {
            "use_quant": self.use_quant,
            "a_mode": self.a_mode,
            "w_mode": self.w_mode,
            "total_replaced": len(self.quant_layers),
            "scope_counts": scope_counts,
            "category_counts": category_counts,
            "layers": self.quant_layers,
        }

    def forward(self, raw_img, snr, return_details=False):
        if self.use_keyframes:
            scores, indices, target_keyframes = select_keyframes(
                self.KFS,
                raw_img,
                self.num_keyframes,
            )
            batch_size, num_keyframes, channels, height, width = target_keyframes.shape
            keyframes = target_keyframes.reshape(batch_size * num_keyframes, channels, height, width)
            semantic_tokens = self.SE(keyframes)
            channel_tokens = self.CH(semantic_tokens.view(semantic_tokens.shape[0], -1), snr)
            recon_keyframes = self.SD(channel_tokens)
            recon_keyframes = recon_keyframes.reshape(batch_size, num_keyframes, *recon_keyframes.shape[1:])
            rx_indices = self.ICH(indices, snr, raw_img.shape[1])
            recon_full = self.VFI(recon_keyframes, rx_indices, raw_img.shape[1])

            if return_details:
                return {
                    "recon_full": recon_full,
                    "recon_key": recon_keyframes,
                    "target_key": target_keyframes,
                    "scores": scores,
                    "indices": indices,
                    "rx_indices": rx_indices,
                }

            return recon_full
        else:
            batch_size, clip_len, channels, height, width = raw_img.shape
            raw_frames = raw_img.reshape(batch_size * clip_len, channels, height, width)
            semantic_tokens = self.SE(raw_frames)
            channel_tokens = self.CH(semantic_tokens.view(semantic_tokens.shape[0], -1), snr)
            recon_full = self.SD(channel_tokens)
            recon_full = recon_full.reshape(batch_size, clip_len, *recon_full.shape[1:])

            if return_details:
                scores = raw_img.new_ones(batch_size, clip_len)
                indices = torch.arange(clip_len, device=raw_img.device).unsqueeze(0).expand(batch_size, -1)
                return {
                    "recon_full": recon_full,
                    "recon_key": recon_full,
                    "target_key": raw_img,
                    "scores": scores,
                    "indices": indices,
                    "rx_indices": indices,
                }

            return recon_full
