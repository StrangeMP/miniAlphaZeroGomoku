# TensorRT Engine Build Scripts

Scripts in this directory convert a third-party custom-format binary KataGo model (`.bin`) into a serialized TensorRT engine (`.trt`) for inference.

## Upstream Reference

- **Pretrained `.bin` model**: https://pub-50274f68e00c4c06b973454d0196ae88.r2.dev/model.bin
- **Original commit**: https://github.com/hzyhhzy/KataGomo/commit/75a7de9555808c184472f309a0e8fd1da1bd49cf
- `modelconfigs.py` is copied directly from that commit.
- `import_model_pytorch.py` reverse-engineers [`export_model_pytorch.py`](https://github.com/hzyhhzy/KataGomo/blob/75a7de9555808c184472f309a0e8fd1da1bd49cf/python/export_model_pytorch.py) from the original repository to reconstruct a PyTorch model from the `.bin` weights.

## Conversion Pipeline

```text
model.bin ──▶ import_model_pytorch.py ──▶ model.pt ──▶ export_to_onnx.py ──▶ model.onnx ──▶ build_engine.py ──▶ engine_<precision>.trt
```

## Files

| File | Description |
| --- | --- |
| `modelconfigs.py` | KataGo model architecture definitions copied from the upstream commit. |
| `import_model_pytorch.py` | Reads a `.bin` model file and saves an inference-only PyTorch checkpoint (`.pt`). |
| `inferencemodel.py` | Wraps `Model` (`BOARD_SIZE = 15`, `TENSOR_SIZE = 15`) to keep only the primary policy channel (excluding pass) and scalar value (`win_prob - loss_prob`), both softmaxed. |
| `export_to_onnx.py` | Loads `../models/model.pt`, wraps it with `InferenceModel`, exports `../models/model.onnx` (opset 13, dynamic batch axis), and verifies outputs against ONNX Runtime. |
| `build_engine.py` | Parses `../models/model.onnx` and builds a serialized TensorRT engine at `../models/engine_<precision>.trt`. |

## Prerequisites

- Python packages: `numpy`, `torch`, `onnx`, `onnxruntime`, `tensorrt`.
- `model_pytorch.py` from the upstream KataGomo commit (imported by `import_model_pytorch.py`, `inferencemodel.py`, and `export_to_onnx.py`, and not included in this directory).

## Usage

Run the scripts from this directory (or with `python/` on `PYTHONPATH`). Configuration values are currently set directly inside each script's `main()` / `__main__` block rather than via CLI flags.

### 1. Import `.bin` to PyTorch (`.pt`)

Edit `config_name`, `bin_file_path`, and `output_pt_path` in `import_model_pytorch.py` (defaults: `"b28c512nbt-mish"`, `C:/Users/StrangeMP/Desktop/model.bin`, `C:/Users/StrangeMP/Desktop/model.pt`), then run:

```bash
python import_model_pytorch.py
```

Place the resulting checkpoint at `models/model.pt` for the next step (or update `checkpoint_path` in `export_to_onnx.py`).

> [!NOTE]
> The exported `.pt` checkpoint is for inference only; optimizer states and training metadata are not stored in `.bin` files.

### 2. Export PyTorch (`.pt`) to ONNX (`.onnx`)

Verify that `config` in `export_to_onnx.py` matches your model (default: `modelconfigs.config_of_name["b28c512nbt-mish"]`), then run:

```bash
python export_to_onnx.py
```

This writes `../models/model.onnx` with dynamic batch dimensions on `input_spatial`, `input_global`, `policy_logits`, and `value_logits`, and checks numerical agreement between PyTorch and ONNX Runtime (`rtol=1e-3`, `atol=1e-4`).

### 3. Build TensorRT Engine (`.trt`)

Adjust `precision` (`"fp32"`, `"fp16"`, or `"int8"`) and `max_batch_size` (default: `32`) in `build_engine.py`, then run:

```bash
python build_engine.py
```

This reads `../models/model.onnx` and saves `../models/engine_<precision>.trt` using a 1 GB workspace and an optimization profile of `MIN=1`, `OPT=max_batch_size`, `MAX=max_batch_size`.

- **`fp16`**: Enables `OBEY_PRECISION_CONSTRAINTS` and constrains eligible FP32 layers to FP16 while preserving explicit FP32 casts used by KataGo's pooling reductions.
- **`int8`**: Placeholder only; no calibration dataset/calibrator is implemented.

Once built, point `inference.engine_path` in `../config.yaml` to the generated `.trt` file.
