import argparse
from pathlib import Path

import torch

from models import SemanticCommunication
from models.quantization_cuda import pack_bilinear_layers


def main():
    parser = argparse.ArgumentParser(description="Pack BiSem's quantized weights for CUDA inference.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--clip-len", type=int, default=16)
    parser.add_argument("--use-keyframes", action="store_true")
    parser.add_argument("--num-keyframes", type=int, default=4)
    parser.add_argument("--channel-dim", type=int, default=64)
    parser.add_argument("--w-mode", choices=["b1", "b1.58"], default="b1.58")
    args = parser.parse_args()

    model = SemanticCommunication(
        clip_len=args.clip_len,
        use_keyframes=args.use_keyframes,
        num_keyframes=args.num_keyframes,
        channel_dim=args.channel_dim,
        use_quant=True,
        w_mode=args.w_mode,
    )
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True), strict=True)
    pack_bilinear_layers(model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print(f"Saved packed checkpoint to {args.out}")


if __name__ == "__main__":
    main()
