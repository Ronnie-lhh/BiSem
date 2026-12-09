import math

import torch
import torch.nn as nn
import numpy as np

def CSI_generator(num_sample, feature_length):
    P_hdB = np.array([0, -8, -17, -21, -25])  # Power characteristics of each channel (dB)
    D_h = [0, 3, 5, 6, 8]  # Delay for each channel (sampling points)
    P_h = 10 ** (P_hdB / 10)  # Power characteristics of each channel
    NH = len(P_hdB)  # Number of multi channels
    LH = D_h[-1] + 1  # Length of the channels (after delay)
    P_h = np.reshape(P_h, (len(D_h), 1))
    a = np.tile(np.sqrt(P_h / 2), num_sample)  # Generate Rayleigh stochastic variable
    A_h_I = np.random.rand(NH, num_sample) * a
    A_h_Q = np.random.rand(NH, num_sample) * a
    h_I = np.zeros((num_sample, LH))
    h_Q = np.zeros((num_sample, LH))
    i = 0
    for index in D_h:
        h_I[:, index] = A_h_I[i, :]
        h_Q[:, index] = A_h_Q[i, :]
        i += 1
    h = torch.complex(torch.tensor(h_I), torch.tensor(h_Q))
    h_fft = torch.fft.fft(h, feature_length // 2)
    return h_fft

def fading_channel(x, snr):
    # Get the shape of the input tensor
    [batch_size, feature_length] = x.shape

    # Reshape the input tensor and convert to complex numbers
    x = torch.reshape(x, (batch_size, -1, 2))
    x_com = torch.complex(x[:, :, 0], x[:, :, 1])

    # Perform FFT on the complex input tensor
    x_fft = torch.fft.fft(x_com)

    h_fft = CSI_generator(batch_size,feature_length).to("cuda")
    # Simulate the effect of the channel on the input signal
    y_fft = h_fft * x_fft
    # Calculate the power of the signal
    xpower = torch.sum(y_fft ** 2) / (feature_length * batch_size // 2)
    # Calculate the noise power based on the SNR
    npower = xpower / 10 ** (snr / 10.0)
    # Generate noise and add it to the signal
    n = torch.randn(batch_size, feature_length // 2, device="cuda") * npower
    y_add = y_fft + n

    # Perform inverse FFT to convert back to time domain
    y = torch.fft.ifft(y_add)

    # Prepare the output tensor
    y_tensor = torch.zeros((y.shape[0], y.shape[1], 2), device="cuda")
    y_tensor[:, :, 0] = y.real
    y_tensor[:, :, 1] = y.imag
    y_tensor = torch.reshape(y_tensor, (batch_size, feature_length))

    return y_tensor


def rayleigh_fading_channel(x, snr_db, per_feature=False):
    """Apply flat Rayleigh fading and AWGN to real-valued features shaped [B, D]."""
    fading_shape = x.shape if per_feature else (x.shape[0], 1)

    h_real = torch.randn(fading_shape, device=x.device, dtype=x.dtype)
    h_imag = torch.randn(fading_shape, device=x.device, dtype=x.dtype)
    fading = torch.sqrt((h_real.pow(2) + h_imag.pow(2)) / 2.0)

    faded = fading * x

    snr_linear = 10 ** (snr_db / 10.0)
    tx_power = x.pow(2).mean(dim=1, keepdim=True).clamp_min(1e-12)
    noise_power = tx_power / snr_linear
    noise_std = torch.sqrt(noise_power)

    noise = torch.randn_like(x) * noise_std
    return faded + noise


def rician_fading_channel(x, snr_db, k_factor=5.0, per_feature=False):
    """Apply flat Rician fading and AWGN to real-valued features shaped [B, D]."""
    fading_shape = x.shape if per_feature else (x.shape[0], 1)

    k = torch.as_tensor(k_factor, device=x.device, dtype=x.dtype)
    los = torch.sqrt(k / (k + 1.0))
    scatter_std = torch.sqrt(1.0 / (2.0 * (k + 1.0)))

    h_real = los + torch.randn(fading_shape, device=x.device, dtype=x.dtype) * scatter_std
    h_imag = torch.randn(fading_shape, device=x.device, dtype=x.dtype) * scatter_std
    fading = torch.sqrt(h_real.pow(2) + h_imag.pow(2))

    faded = fading * x

    snr_linear = 10 ** (snr_db / 10.0)
    tx_power = x.pow(2).mean(dim=1, keepdim=True).clamp_min(1e-12)
    noise_power = tx_power / snr_linear
    noise_std = torch.sqrt(noise_power)

    noise = torch.randn_like(x) * noise_std
    return faded + noise


class SemanticChannel(nn.Module):
    def __init__(self, channel="awgn"):
        super().__init__()
        self.channel = channel.lower()

    def forward(self, x, snr):
        if self.channel == "awgn":
            return awgn_channel(x, snr)
        if self.channel == "rayleigh":
            return rayleigh_fading_channel(x, snr)
        if self.channel == "rician":
            return rician_fading_channel(x, snr)


class IndexChannel(nn.Module):
    def __init__(self, channel="awgn"):
        super().__init__()
        self.channel = SemanticChannel(channel)

    def forward(self, indices, snr, clip_len):
        if indices.shape[1] <= 2:
            return indices

        bit_width = math.ceil(math.log2(clip_len))
        middle = indices[:, 1:-1]
        weights = 2 ** torch.arange(bit_width - 1, -1, -1, device=indices.device, dtype=torch.long)
        bits = ((middle.unsqueeze(-1) // weights) % 2).float()

        symbols = bits.flatten(1).mul(2).sub(1)
        if self.channel.channel == "awgn":
            noise_std = 10 ** (-snr / 20.0)
            received = symbols + torch.randn_like(symbols) * noise_std
        else:
            received = self.channel(symbols, snr)
        decoded_bits = (received > 0).long().view_as(bits)
        decoded_middle = (decoded_bits * weights).sum(dim=-1).clamp(1, clip_len - 2)

        first = torch.zeros(indices.shape[0], 1, dtype=torch.long, device=indices.device)
        last = torch.full((indices.shape[0], 1), clip_len - 1, dtype=torch.long, device=indices.device)
        return torch.sort(torch.cat([first, decoded_middle, last], dim=1), dim=1).values


def awgn_channel(x, snr_db):
    snr_linear = 10 ** (snr_db / 10.0)
    signal_power = x.square().mean(dim=1, keepdim=True).clamp_min(1e-12)
    noise = torch.randn_like(x)
    # Pair real latents as I/Q and normalize their average complex power.
    scale = (2 * signal_power).sqrt()
    iq = x.reshape(x.shape[0], -1, 2)
    noise_iq = (noise * math.sqrt(0.5 / snr_linear)).reshape_as(iq)
    symbols = torch.complex(*iq.unbind(-1)) / scale
    received = symbols + torch.complex(*noise_iq.unbind(-1))
    return torch.view_as_real(received * scale).flatten(1)


def underwater_channel(x, snr_db, fs=48000, fc=10000, c=1500, v=1):
    """Simulate multipath, frequency attenuation, Doppler shift, and underwater noise."""
    batch_size, seq_len = x.shape
    device = x.device

    # Three-path shallow-water model: direct, surface, and bottom paths.
    num_paths = 3
    delays = torch.tensor([0.0, 0.002, 0.005], device=device)
    path_gains = torch.tensor([0.0, -3.0, -6.0], device=device)
    path_gains = 10 ** (path_gains / 20.0)

    delay_samples = (delays * fs).long()
    max_delay = delay_samples.max()

    multipath_signal = torch.zeros(batch_size, seq_len + max_delay, device=device)

    for i in range(num_paths):
        delayed_x = torch.zeros_like(multipath_signal)
        delayed_x[:, delay_samples[i]:delay_samples[i] + seq_len] = x * path_gains[i]
        multipath_signal += delayed_x

    multipath_signal = multipath_signal[:, :seq_len]

    # Simplified frequency-dependent attenuation.
    freq = torch.linspace(0, fs / 2, seq_len, device=device)
    alpha = 0.1 * (freq / 1000) ** 2
    distance = 50
    freq_atten = 10 ** (-(alpha * distance) / 20.0)

    x_fft = torch.fft.fft(multipath_signal)
    x_fft_atten = x_fft * freq_atten
    signal_after_atten = torch.fft.ifft(x_fft_atten).real

    max_doppler = (v / c) * fc
    t = torch.linspace(0, seq_len / fs, seq_len, device=device)
    doppler_phase = torch.exp(1j * 2 * torch.pi * max_doppler * t).real
    signal_after_doppler = signal_after_atten * doppler_phase

    signal_power = torch.mean(torch.square(signal_after_doppler))
    noise_power = signal_power / (10 ** (snr_db / 10.0))
    noise = torch.randn(batch_size, seq_len, device=device) * torch.sqrt(noise_power)
    noise_fft = torch.fft.fft(noise)
    noise_fft[:, seq_len // 5:] *= 0.3
    noise = torch.fft.ifft(noise_fft).real

    received_signal = signal_after_doppler + noise

    return received_signal
