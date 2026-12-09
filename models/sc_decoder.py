import torch
import torch.nn as nn
from functools import partial
from timm.models.vision_transformer import PatchEmbed, Block

from utils.pos_embed import get_2d_sincos_pos_embed

class VitDecoder(nn.Module):
    """Reconstruct images from semantic tokens with an MAE-style ViT decoder."""
    def __init__(self, img_size=224, patch_size=16, in_chans=3,
                 embed_dim=768, depth=12, num_heads=16,
                 decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
                 mlp_ratio=4., norm_layer=partial(nn.LayerNorm, eps=1e-6)):
        super().__init__()

        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.norm = norm_layer(embed_dim)
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)

        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches, decoder_embed_dim),
                                              requires_grad=False)
        
        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for _ in range(decoder_depth)
        ])

        self.decoder_norm = norm_layer(decoder_embed_dim)
        
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size ** 2 * in_chans, bias=True)

        self.Upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

        self.initialize_weights()

    def initialize_weights(self):
        decoder_pos_embed = get_2d_sincos_pos_embed(
            self.decoder_pos_embed.shape[-1],
            int(self.patch_embed.num_patches ** .5),
            cls_token=False
        )
        self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def patchify(self, imgs):
        p = self.patch_embed.patch_size[0]
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], 3, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p ** 2 * 3))
        return x

    def unpatchify(self, x):
        p = self.patch_embed.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, 3))
        x = torch.einsum("nhwpqc->nchpwq", x)
        imgs = x.reshape(shape=(x.shape[0], 3, h * p, h * p))
        return imgs

    def forward(self, x):
        x = self.decoder_embed(x)

        x = x + self.decoder_pos_embed

        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)

        x = self.decoder_pred(x)

        x_r = self.unpatchify(x)
        return x_r


class SemanticDecoder(nn.Module):
    def __init__(self, dec_ckpt=None, use_quant=False, channel_dim=768, a_mode="int8", w_mode="b1.58"):
        super().__init__()
        self.head_1 = VitDecoder()
        self.num_patches = self.head_1.decoder_pos_embed.shape[1]
        self.semantic_dim = self.head_1.decoder_embed.in_features
        self.channel_dim = channel_dim
        self.channel_proj = (
            nn.Identity()
            if channel_dim == self.semantic_dim
            else nn.Linear(channel_dim, self.semantic_dim)
        )
        self.quant_layers = []
        if dec_ckpt is not None:
            checkpoint = torch.load(dec_ckpt, map_location="cpu", weights_only=True)
            self.head_1.load_state_dict(checkpoint, strict=False)

        if use_quant:
            from .quantization import replace_linear_with_bilinear
            self.quant_layers = replace_linear_with_bilinear(
                self.head_1,
                a_mode=a_mode,
                w_mode=w_mode,
                replace_qkv=True,
                replace_proj=True,
                replace_mlp=True,
                scope="decoder",
                name_prefix="decoder",
            )
            print(f"[Quant] Decoder replaced Linear -> BiLinear: {len(self.quant_layers)}")

        if isinstance(self.channel_proj, nn.Linear):
            nn.init.xavier_uniform_(self.channel_proj.weight)
            if self.channel_proj.bias is not None:
                nn.init.constant_(self.channel_proj.bias, 0)

    def forward(self, se):
        se = se.view(se.shape[0], self.num_patches, self.channel_dim)
        se = self.channel_proj(se)
        rec_img = self.head_1(se)
        return rec_img
