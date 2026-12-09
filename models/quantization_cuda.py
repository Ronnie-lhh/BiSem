import torch
from timm.layers.attention import maybe_add_mask
from timm.models.vision_transformer import Block
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .quantization import BiLinear


class PackedBiLinear(nn.Module):
    def __init__(self, layer, empty):
        super().__init__()
        self.in_features = layer.in_features
        self.out_features = layer.out_features
        self.w_mode = layer.w_mode
        bits = 1 if self.w_mode == "b1" else 2
        values_per_byte = 8 // bits

        if empty:
            qweight = torch.empty(self.out_features, self.in_features // values_per_byte, dtype=torch.int8)
            w_scale = torch.empty(1)
            bias = torch.empty(self.out_features if layer.bias is not None else 0)
        else:
            weight = layer.weight.detach().float()
            w_scale = weight.abs().mean().clamp_min(1e-5).view(1)
            if self.w_mode == "b1":
                codes = (weight > weight.mean()).to(torch.uint8)
            else:
                codes = (torch.round(weight / w_scale).clamp(-1, 1) + 2).to(torch.uint8)
            qweight = codes[:, ::values_per_byte].clone()
            for offset in range(1, values_per_byte):
                qweight |= codes[:, offset::values_per_byte] << (bits * offset)
            qweight = qweight.to(torch.int8)
            bias = layer.bias.detach().float() if layer.bias is not None else weight.new_empty(0)

        self.register_buffer("qweight", qweight.contiguous())
        self.register_buffer("w_scale", w_scale)
        self.register_buffer("bias", bias.contiguous())

    def forward(self, x):
        import bisem_cuda_kernels

        shape = x.shape
        x = x.reshape(-1, shape[-1]).float().contiguous()
        kernel = (
            bisem_cuda_kernels.bilinear_w1_forward_float
            if self.w_mode == "b1"
            else bisem_cuda_kernels.bilinear_w1p58_forward_float
        )
        output = kernel(x, self.qweight, self.w_scale, self.bias)
        return output.reshape(*shape[:-1], self.out_features)

    def forward_quantized(self, x, x_scale, shape):
        import bisem_cuda_kernels

        kernel = (
            bisem_cuda_kernels.bilinear_w1_forward
            if self.w_mode == "b1"
            else bisem_cuda_kernels.bilinear_w1p58_forward
        )
        output = kernel(x, self.qweight, x_scale, self.w_scale, self.bias)
        return output.reshape(*shape[:-1], self.out_features)


class Int8BiLinear(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.out_features = layer.out_features
        bits = 1 if layer.w_mode == "b1" else 2
        shifts = torch.arange(0, 8, bits, device=layer.qweight.device, dtype=torch.int8)
        codes = (layer.qweight.unsqueeze(-1) >> shifts) & ((1 << bits) - 1)
        weight = codes * 2 - 1 if bits == 1 else codes - 2
        weight = weight.reshape(self.out_features, layer.in_features)
        self.register_buffer("weight_t_int8", weight.t().contiguous())
        self.register_buffer("w_scale", layer.w_scale)
        self.register_buffer("bias", layer.bias)

    def forward(self, x):
        import bisem_cuda_kernels

        shape = x.shape
        x = x.reshape(-1, shape[-1]).float().contiguous()
        quantized, scale = bisem_cuda_kernels.activation_quant_int8(x)
        return self.forward_quantized(quantized, scale, shape)

    def forward_quantized(self, x, x_scale, shape):
        import bisem_cuda_kernels

        output = torch._int_mm(x, self.weight_t_int8)
        output = bisem_cuda_kernels.int8mm_epilogue(output, x_scale, self.w_scale, self.bias)
        return output.reshape(*shape[:-1], self.out_features)


def pack_bilinear_layers(module, *, empty=False):
    for name, child in module.named_children():
        if isinstance(child, BiLinear):
            setattr(module, name, PackedBiLinear(child, empty))
        else:
            pack_bilinear_layers(child, empty=empty)


def _layernorm_quant(x, norm):
    import bisem_cuda_kernels

    shape = x.shape
    x = x.reshape(-1, shape[-1]).float().contiguous()
    quantized, scale = bisem_cuda_kernels.layernorm_quant_int8(x, norm.weight, norm.bias, norm.eps)
    return quantized, scale, shape


class FusedBiLinearBlock(nn.Module):
    def __init__(self, block, fp16_attention):
        super().__init__()
        self.norm1 = block.norm1
        self.attn = block.attn
        self.ls1 = block.ls1
        self.drop_path1 = block.drop_path1
        self.norm2 = block.norm2
        self.mlp = block.mlp
        self.ls2 = block.ls2
        self.drop_path2 = block.drop_path2
        self.fp16_attention = fp16_attention

    def forward(self, x, attn_mask=None):
        import bisem_cuda_kernels

        x = x + self.drop_path1(self.ls1(self.forward_attention(x, attn_mask)))
        mlp = self.mlp
        hidden = mlp.fc1.forward_quantized(*_layernorm_quant(x, self.norm2))
        shape = hidden.shape
        hidden = hidden.reshape(-1, shape[-1]).float().contiguous()
        quantized, scale = bisem_cuda_kernels.gelu_quant_int8(hidden)
        output = mlp.drop2(mlp.fc2.forward_quantized(quantized, scale, shape))
        return x + self.drop_path2(self.ls2(output))

    def forward_attention(self, x, attn_mask):
        attn = self.attn
        batch, tokens, _ = x.shape
        qkv = attn.qkv.forward_quantized(*_layernorm_quant(x, self.norm1))
        if self.fp16_attention and attn.fused_attn:
            qkv = qkv.half()
        qkv = qkv.reshape(batch, tokens, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = attn.q_norm(q), attn.k_norm(k)

        if self.fp16_attention and attn.fused_attn:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            x = x.float()
        elif attn.fused_attn:
            x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            scores = (q * attn.scale) @ k.transpose(-2, -1)
            scores = maybe_add_mask(scores, attn_mask)
            x = scores.softmax(dim=-1) @ v

        x = x.transpose(1, 2).reshape(batch, tokens, attn.attn_dim)
        return attn.proj_drop(attn.proj(attn.norm(x)))


def prepare_cuda_layers(module, *, jetson):
    for name, child in module.named_children():
        if isinstance(child, PackedBiLinear):
            shape = (child.in_features, child.out_features)
            if jetson or shape in ((768, 2304), (768, 3072), (3072, 768)):
                setattr(module, name, Int8BiLinear(child))
        else:
            prepare_cuda_layers(child, jetson=jetson)
            if isinstance(child, Block) and hasattr(child.attn.qkv, "forward_quantized"):
                setattr(module, name, FusedBiLinearBlock(child, fp16_attention=jetson))
