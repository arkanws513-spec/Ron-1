# Ron-1 native core: two-computer training

This procedure continues **one checkpoint sequentially** across KAMAL-PC and GATE-PC. Do not train two independent copies and average their weights.

## 1. Shared starting point

- Immutable seed: `core/weights/ron1-native-initial.pt`
- Architecture: `core/config.json`
- Training code: `core/train.py`
- Validation code: `core/evaluate.py`
- Dataset: CIDAR, Apache-2.0; preparation script: `scripts/prepare_cidar.py`

The seed is the original deterministic random initialization. It is not trained language knowledge.

## 2. Prepare the same corpus on each machine

Install the training requirements, then prepare CIDAR. If the Parquet file already exists locally, pass its path:

```powershell
python -m pip install -r requirements-training.txt
python scripts/prepare_cidar.py --input "PATH_TO_CIDAR_PARQUET" --output-dir data/ron-cidar
```

If the file is not present, omit `--input`; the script downloads the published CIDAR Parquet file. The split is deterministic (seed 1701): 90% train, 10% validation. Only `train.txt` is used for training.

## 3. Stage one on KAMAL-PC

Use the immutable seed as input and save a separate checkpoint:

```powershell
python core/train.py --data data/ron-cidar/train.txt --resume-from core/weights/ron1-native-initial.pt --output core/weights/ron1-native-stage1.pt --steps 1500 --batch-size 16 --device auto --machine-label KAMAL-PC
```

## 4. Transfer the checkpoint through GitHub

Publish `ron1-native-stage1.pt` as a versioned file under `core/weights/` and record its SHA-256. Do not replace the immutable seed.

## 5. Continue on GATE-PC

Pull the stage-one checkpoint and continue from it:

```powershell
python core/train.py --data data/ron-cidar/train.txt --resume-from core/weights/ron1-native-stage1.pt --output core/weights/ron1-native-stage2.pt --steps 1500 --batch-size 16 --device auto --machine-label GATE-PC
```

## 6. Evaluate and preserve

```powershell
python core/evaluate.py --checkpoint core/weights/ron1-native-stage2.pt --data data/ron-cidar/validation.txt --device auto --max-windows 200
```

Keep the initial seed and each stage checkpoint. Promote a checkpoint only after comparing validation loss and Arabic generation samples. Byte-level validation loss is a narrow training diagnostic, not proof of conversational ability.

## Hardware note

The trainer selects CUDA automatically when PyTorch can see a compatible GPU; otherwise it uses CPU. KAMAL-PC is the preferred first stage if CUDA is available. GATE-PC can continue the same checkpoint on CPU. The two stages are sequential continuation, not simultaneous distributed gradient training.
