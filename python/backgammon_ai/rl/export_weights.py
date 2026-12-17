from __future__ import annotations

import argparse
import struct
from pathlib import Path

import torch

from backgammon_ai.rl.model import TDGammonNet


def export_weights_bin(checkpoint_path: str | Path, output_path: str | Path) -> Path:
    ckpt_path = Path(checkpoint_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        input_dim = int(ckpt.get("input_dim", 198))
        hidden_dim = int(ckpt.get("hidden_dim", 128))
        state = ckpt["model_state_dict"]
    else:
        input_dim = 198
        hidden_dim = 128
        state = ckpt

    model = TDGammonNet(input_dim=input_dim, hidden_dim=hidden_dim)
    model.load_state_dict(state)
    model.eval()

    output_dim = model.l3.out_features
    tensors = [
        model.l1.weight.detach().cpu().contiguous().numpy().astype("<f4"),
        model.l1.bias.detach().cpu().contiguous().numpy().astype("<f4"),
        model.l2.weight.detach().cpu().contiguous().numpy().astype("<f4"),
        model.l2.bias.detach().cpu().contiguous().numpy().astype("<f4"),
        model.l3.weight.detach().cpu().contiguous().numpy().astype("<f4"),
        model.l3.bias.detach().cpu().contiguous().numpy().astype("<f4"),
    ]

    with out_path.open("wb") as f:
        f.write(struct.pack("<III", input_dim, hidden_dim, output_dim))
        for arr in tensors:
            f.write(arr.tobytes())

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export TDGammonNet weights to compact binary for WASM")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/td_best.pt")
    parser.add_argument("--output", type=str, default="pwa/assets/td_best.bin")
    args = parser.parse_args()

    out = export_weights_bin(args.checkpoint, args.output)
    print(f"Exported {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
