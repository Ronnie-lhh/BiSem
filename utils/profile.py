import torch
from thop import profile as thop_profile

def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

class WrapForThop(torch.nn.Module):
    """Bind SNR so THOP can profile a conventional forward(x) interface."""
    def __init__(self, model, snr):
        super().__init__()
        self.model = model
        self.snr = snr
    def forward(self, x):
        return self.model(x, self.snr)

def measure_macs_params_thop(model, snr, device, input_shape=(1,3,224,224)):
    """
    Returns: (macs, params) from thop
    """
    model = model.to(device).eval()
    x = torch.randn(*input_shape, device=device)
    wrap = WrapForThop(model, snr=snr).to(device).eval()
    with torch.no_grad():
        macs, params = thop_profile(wrap, inputs=(x,), verbose=False)
    return macs, params
