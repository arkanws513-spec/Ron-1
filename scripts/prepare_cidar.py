"""Prepare CIDAR Arabic instructions as a deterministic Ron-1 byte-level corpus."""
import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path

DEFAULT_URL = "https://huggingface.co/datasets/arbml/CIDAR/resolve/main/data/train-00000-of-00001-b2881e1b9f14c3b1.parquet"
EXPECTED_SOURCE_SHA256 = "e8f6c72e88f0039d1da1d078fe39daf285c99e5e8644c0bf4d7367c899362729"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="", help="Local CIDAR parquet; if omitted it is downloaded")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output-dir", default="data/ron-cidar")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1701)
    args = parser.parse_args()

    if not 0.05 <= args.validation_fraction <= 0.3:
        raise SystemExit("validation-fraction must be between 0.05 and 0.30")

    source = Path(args.input) if args.input else Path(args.output_dir) / "CIDAR.parquet"
    source.parent.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        if args.input:
            raise SystemExit(f"CIDAR parquet not found: {source}")
        print(f"Downloading CIDAR from {args.url}", flush=True)
        urllib.request.urlretrieve(args.url, source)

    source_hash = sha256_file(source)
    if source_hash != EXPECTED_SOURCE_SHA256:
        raise SystemExit(
            f"CIDAR source checksum mismatch: expected {EXPECTED_SOURCE_SHA256}, got {source_hash}"
        )

    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise SystemExit("Install pyarrow first: python -m pip install pyarrow") from exc

    table = parquet.read_table(source)
    required = {"instruction", "output"}
    if not required.issubset(set(table.column_names)):
        raise SystemExit(f"CIDAR columns missing; found {table.column_names}")
    rows = table.select(["instruction", "output"]).to_pylist()

    examples = []
    for row in rows:
        instruction = (row.get("instruction") or "").strip()
        response = (row.get("output") or "").strip()
        if instruction and response:
            examples.append((instruction, response))
    if len(examples) < 1000:
        raise SystemExit(f"Only {len(examples)} valid examples found; refusing to prepare a tiny corpus.")

    random.Random(args.seed).shuffle(examples)
    validation_count = max(1, int(len(examples) * args.validation_fraction))
    validation = examples[:validation_count]
    training = examples[validation_count:]

    def render(items):
        return "\n\n".join(f"المستخدم: {question}\nرون: {answer}" for question, answer in items) + "\n"

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_path = output / "train.txt"
    validation_path = output / "validation.txt"
    train_path.write_text(render(training), encoding="utf-8")
    validation_path.write_text(render(validation), encoding="utf-8")

    manifest = {
        "dataset": "arbml/CIDAR",
        "source_url": args.url,
        "license": "Apache-2.0",
        "citation": "Alyafeai et al. (2024), CIDAR: Culturally Relevant Instruction Dataset For Arabic, Findings of ACL 2024, https://aclanthology.org/2024.findings-acl.764/",
        "source_parquet_sha256": sha256_file(source),
        "total_valid_examples": len(examples),
        "train_examples": len(training),
        "validation_examples": len(validation),
        "validation_fraction": args.validation_fraction,
        "split_seed": args.seed,
        "train_sha256": sha256_file(train_path),
        "validation_sha256": sha256_file(validation_path),
        "note": "Validation examples are excluded from training. This is a small from-scratch byte-level model; dataset preparation does not imply conversational competence.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
