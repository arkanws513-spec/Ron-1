# Ron-1 native weights

`ron1-native-initial.pt` is the reproducible seed checkpoint for Ron-1's original from-scratch native Transformer in `core/ron1_core.py`.

- Architecture/config: `core/config.json`
- Tokenizer: UTF-8 byte tokenizer (259 IDs)
- Initialization: deterministic seed from `core/config.json`
- Status: initial random weights only; not trained and not a conversational model
- Training code: `core/train.py`

The separate ONNX shards under the repository-root `weights/` directory belong to the browser inference model and are not the native-core checkpoint. Never overwrite this seed checkpoint with a trained checkpoint; save training runs as versioned files and retain rollback copies.
