import torch
import torch.nn as nn
import torch.nn.functional as F


def activation_quant_int8(x):
    scale = 127.0 / x.abs().max(dim=-1, keepdim=True).values.clamp_(min=1e-5)   # per-token scale
    y = (x * scale).round().clamp_(-128, 127) / scale
    return y


def activation_quant_b1p58(x):
    scale = 1.0 / x.abs().mean(dim=-1, keepdim=True).clamp_(min=1e-5)
    y = (x * scale).round().clamp_(-1, 1) / scale
    return y


def activation_quant_b1(x):
    scale = x.abs().mean(dim=-1, keepdim=True).clamp_(min=1e-5)
    y = torch.where(x >= 0, scale, -scale)
    return y


def weight_quant_b1p58(w):
    scale = 1.0 / w.abs().mean().clamp_(min=1e-5)   # per-tensor scale
    # scale = 1.0 / w.abs().mean(dim=1, keepdim=True).clamp_(min=1e-5)  # per-out-channel scale
    u = (w * scale).round().clamp_(-1, 1) / scale
    return u


def weight_quant_b1(w):
    scale = w.abs().mean()  # per-tensor scale
    e = w.mean()
    # scale = w.abs().mean(dim=1, keepdim=True)  # per-out-channel scale
    # e = w.mean(dim=1, keepdim=True)
    u = (w - e).sign() * scale
    return u
    

class BiLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, a_mode="int8", w_mode="b1.58"):
        super().__init__(in_features, out_features, bias=bias)
        self.a_mode = a_mode
        self.w_mode = w_mode
        assert a_mode in ("int8", "b1.58", "b1"), "Currently only int8, b1.58 and b1 activation quantization modes are supported."
        assert w_mode in ("b1.58", "b1"), "Currently only b1.58 and b1 weight quantization modes are supported."

    def _quant_x(self, x):
        if self.a_mode == "int8":
            return activation_quant_int8(x)
        if self.a_mode == "b1.58":
            return activation_quant_b1p58(x)
        return activation_quant_b1(x)
    
    def _quant_w(self):
        if self.w_mode == "b1.58":
            wq = weight_quant_b1p58(self.weight)
            return wq
        if self.w_mode == "b1":
            wq = weight_quant_b1(self.weight)
            return wq

    def forward(self, x):
        orig_shape = x.shape    # x: [B,N,C] or [B,C] or [...,C]
        x = x.reshape(-1, orig_shape[-1])  # [*, C]

        if self.training:
            # Training: A trick for implementing Straight-Through-Estimator (STE) using detach()
            w = self.weight
            xq = x + (self._quant_x(x) - x).detach()
            wq = self._quant_w()
            wq = w + (wq - w).detach()
            y = F.linear(xq, wq, self.bias)
        else:
            # Inference: no STE
            xq = self._quant_x(x)
            wq = self._quant_w()
            y = F.linear(xq, wq, self.bias)

        return y.reshape(*orig_shape[:-1], -1)
    

def _layer_name(name_prefix, module_name, child_name):
    return ".".join(part for part in (name_prefix, module_name, child_name) if part)


def _replace_linear(module: nn.Module, name: str, *, layer_name, category, scope, a_mode="int8", w_mode="b1.58"):
    old = getattr(module, name)
    if type(old) is not nn.Linear:
        return None

    has_bias = old.bias is not None
    record = {
        "scope": scope,
        "name": layer_name,
        "category": category,
        "old_type": type(old).__name__,
        "new_type": "BiLinear",
        "in_features": old.in_features,
        "out_features": old.out_features,
        "bias": has_bias,
        "weight_shape": list(old.weight.shape),
        "bias_shape": list(old.bias.shape) if has_bias else None,
        "num_parameters": old.weight.numel() + (old.bias.numel() if has_bias else 0),
        "a_mode": a_mode,
        "w_mode": w_mode,
    }
    new = BiLinear(old.in_features, old.out_features, bias=(old.bias is not None),
                    a_mode=a_mode, w_mode=w_mode)
    new.weight.data.copy_(old.weight.data)
    if old.bias is not None:
        new.bias.data.copy_(old.bias.data)
    setattr(module, name, new)
    return record


def replace_linear_with_bilinear(
    model: nn.Module,
    a_mode="int8",
    w_mode="b1.58",
    replace_qkv=True,
    replace_proj=True,
    replace_mlp=True,
    scope="model",
    name_prefix="",
):
    records = []
    for module_name, m in model.named_modules():
        # Attention
        if hasattr(m, "attn"):
            attn = getattr(m, "attn")
            if replace_qkv and hasattr(attn, "qkv"):
                record = _replace_linear(
                    attn,
                    "qkv",
                    layer_name=_layer_name(name_prefix, module_name, "attn.qkv"),
                    category="attn.qkv",
                    scope=scope,
                    a_mode=a_mode,
                    w_mode=w_mode,
                )
                if record is not None:
                    records.append(record)
            if replace_proj and hasattr(attn, "proj"):
                record = _replace_linear(
                    attn,
                    "proj",
                    layer_name=_layer_name(name_prefix, module_name, "attn.proj"),
                    category="attn.proj",
                    scope=scope,
                    a_mode=a_mode,
                    w_mode=w_mode,
                )
                if record is not None:
                    records.append(record)
        # MLP
        if replace_mlp and hasattr(m, "mlp"):
            mlp = getattr(m, "mlp")
            if hasattr(mlp, "fc1"):
                record = _replace_linear(
                    mlp,
                    "fc1",
                    layer_name=_layer_name(name_prefix, module_name, "mlp.fc1"),
                    category="mlp.fc1",
                    scope=scope,
                    a_mode=a_mode,
                    w_mode=w_mode,
                )
                if record is not None:
                    records.append(record)
            if hasattr(mlp, "fc2"):
                record = _replace_linear(
                    mlp,
                    "fc2",
                    layer_name=_layer_name(name_prefix, module_name, "mlp.fc2"),
                    category="mlp.fc2",
                    scope=scope,
                    a_mode=a_mode,
                    w_mode=w_mode,
                )
                if record is not None:
                    records.append(record)
    return records
