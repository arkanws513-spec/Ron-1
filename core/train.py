"""Train Ron-1 native weights; supports CPU/GPU and checkpoint handoff between machines."""
import argparse
import hashlib
import os
import platform
import random
from pathlib import Path

import torch
from torch.optim import AdamW

from ron1_core import ByteTokenizer, Ron1Core, load_config, parameter_count


def read_corpus(path):
    path = Path(path)
    if path.is_dir():
        preferred = path / "train.txt"
        files = [preferred] if preferred.is_file() else sorted(
            file for file in path.rglob("*.txt")
            if not any(part.lower() in {"validation", "valid", "test"} for part in file.parts)
        )
    else:
        files = [path]
    ids = []
    tok = ByteTokenizer()
    for file in files:
        try:
            text = file.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if text:
            ids.extend(tok.encode(text, add_bos=True, add_eos=True))
    if len(ids) < 3:
        raise SystemExit(f"No usable UTF-8 text corpus found at {path}.")
    return torch.tensor(ids, dtype=torch.long)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


def save_checkpoint(path, model, optimizer, config, step, data_hash, device, label):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format": "ron1-native-state-dict-v1",
        "model_name": "Ron-1 Native Core",
        "config": config,
        "step": int(step),
        "trained": int(step) > 0,
        "state_dict": cpu_tree(model.state_dict()),
        "optimizer_state_dict": cpu_tree(optimizer.state_dict()),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "metadata": {
            "machine": label or platform.node(),
            "platform": platform.platform(),
            "device": str(device),
            "corpus_sha256": data_hash,
        },
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="UTF-8 training .txt file")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--output", default="core/weights/ron1-native.pt")
    parser.add_argument("--resume-from", default=None, help="Checkpoint from the previous machine/stage")
    parser.add_argument("--resume", action="store_true", help="Resume from --output (legacy option)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-threads", type=int, default=0, help="CPU threads; 0 keeps PyTorch default")
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--machine-label", default="")
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.lr <= 0 or args.save_every < 1:
        raise SystemExit("steps, batch-size and save-every must be positive; lr must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable.")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if device.type == "cpu" and args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    config = load_config()
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])

    model = Ron1Core(config).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    output = Path(args.output)
    resume_path = Path(args.resume_from) if args.resume_from else (output if args.resume else None)
    start_step = 0

    if resume_path:
        if not resume_path.is_file():
            raise SystemExit(f"Resume checkpoint not found: {resume_path}")
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        if checkpoint.get("format") != "ron1-native-state-dict-v1":
            raise SystemExit("Unsupported checkpoint format.")
        if checkpoint.get("config") != config:
            raise SystemExit("Checkpoint architecture does not match core/config.json.")
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        start_step = int(checkpoint.get("step", 0))
        if checkpoint.get("optimizer_state_dict"):
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            for state in optimizer.state.values():
                for key, value in state.items():
                    if torch.is_tensor(value):
                        state[key] = value.to(device)
        if checkpoint.get("torch_rng_state") is not None:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if device.type == "cuda" and checkpoint.get("cuda_rng_state_all"):
            try:
                torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
            except Exception:
                pass
        print(f"Resumed from {resume_path} at step {start_step}", flush=True)

    data_path = Path(args.data)
    data = read_corpus(data_path)
    data_hash = sha256_file(data_path)
    length = min(config["max_seq_len"], data.numel() - 1)
    if length < 2:
        raise SystemExit("Training corpus is too short.")

    model.train()
    final_step = start_step
    for step in range(start_step, start_step + args.steps):
        starts = torch.randint(0, data.numel() - length, (args.batch_size,))
        x = torch.stack([data[int(pos):int(pos) + length] for pos in starts]).to(device)
        y = torch.stack([data[int(pos) + 1:int(pos) + length + 1] for pos in starts]).to(device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_step = step + 1

        if final_step % args.save_every == 0:
            save_checkpoint(output, model, optimizer, config, final_step, data_hash, device, args.machine_label)
            print(f"step={final_step} loss={loss.item():.4f} saved={output}", flush=True)
        elif step == start_step:
            print(f"step={final_step} loss={loss.item():.4f} device={device}", flush=True)

    save_checkpoint(output, model, optimizer, config, final_step, data_hash, device, args.machine_label)
    print(f"Saved {output}; total_steps={final_step}; parameters={parameter_count(model):,}; device={device}", flush=True)


if __name__ == "__main__":
    main()
