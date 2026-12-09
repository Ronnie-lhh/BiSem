import torch
import torch.nn as nn
import timm
from safetensors.torch import load_file

class SemanticEncoder(nn.Module):
    """Extract compact semantic tokens with a Vision Transformer."""
    def __init__(self, pretrained=True, model_type="vit_base_patch16_224", enc_ckpt=None, use_quant=False, channel_dim=768, a_mode="int8", w_mode="b1.58"):
        super().__init__()
        self.ViT = timm.create_model(model_type, pretrained=pretrained)
        self.semantic_dim = self.ViT.embed_dim
        self.channel_dim = channel_dim
        self.channel_proj = (
            nn.Identity()
            if channel_dim == self.semantic_dim
            else nn.Linear(self.semantic_dim, channel_dim)
        )
        self.quant_layers = []

        if enc_ckpt is not None:
            if enc_ckpt.endswith(".safetensors"):
                checkpoint = load_file(enc_ckpt)
            else:
                checkpoint = torch.load(enc_ckpt, map_location="cpu")
            self.ViT.load_state_dict(checkpoint, strict=False)

        if use_quant:
            from .quantization import replace_linear_with_bilinear
            self.quant_layers = replace_linear_with_bilinear(
                self.ViT,
                a_mode=a_mode,
                w_mode=w_mode,
                replace_qkv=True,
                replace_proj=True,
                replace_mlp=True,
                scope="encoder",
                name_prefix="encoder",
            )
            print(f"[Quant] Encoder replaced Linear -> BiLinear: {len(self.quant_layers)}")

        if isinstance(self.channel_proj, nn.Linear):
            nn.init.xavier_uniform_(self.channel_proj.weight)
            if self.channel_proj.bias is not None:
                nn.init.constant_(self.channel_proj.bias, 0)

    def forward(self, x):
        # [B, 197, 768] -> drop CLS -> [B,196,768]
        tokens = self.ViT.forward_features(x)[:, 1:]
        return self.channel_proj(tokens)
