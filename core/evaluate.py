"""Measure Ron-1 native byte-level next-token loss on a held-out UTF-8 corpus."""
import argparse
import json
import math
from pathlib import Path

import torch
from ron1_core import ByteTokenizer, Ron1Core


def encode_file(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        raise SystemExit(f"Validation file is empty: {path}")
    return torch.tensor(ByteTokenizer().encode(text, add_bos=True, add_eos=True), dtype=torch.long)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-windows", type=int, default=200)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable.")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "ron1-native-state-dict-v1":
        raise SystemExit("Unsupported checkpoint format.")
    model = Ron1Core(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    data = encode_file(args.data)
    width = int(checkpoint["config"]["max_seq_len"])
    total_loss = 0.0
    total_tokens = 0
    windows = 0

    with torch.inference_mode():
        for start in range(0, max(1, data.numel() - 1), width):
            x = data[start:start + width]
            y = data[start + 1:start + width + 1]
            if x.numel() < 2 or y.numel() != x.numel():
                continue
            _, loss = model(x.unsqueeze(0).to(device), y.unsqueeze(0).to(device))
            total_loss += float(loss.item()) * y.numel()
            total_tokens += y.numel()
            windows += 1
            if windows >= args.max_windows:
                break

    if total_tokens == 0:
        raise SystemExit("No validation windows were evaluated.")
    mean_loss = total_loss / total_tokens
    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": int(checkpoint.get("step", 0)),
        "validation_file": str(args.data),
        "device": str(device),
        "windows": windows,
        "tokens": total_tokens,
        "byte_level_nll": mean_loss,
        "byte_level_perplexity": math.exp(min(mean_loss, 50)),
        "interpretation": "Next-byte validation only; not a direct measure of conversational quality.",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
