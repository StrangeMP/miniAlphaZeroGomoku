import torch
import torch.nn as nn
import onnx
import onnxruntime
import numpy as np
from pathlib import Path

# Import your model definition and configuration
import modelconfigs
from model_pytorch import Model
from inferencemodel import InferenceModel, BOARD_SIZE, TENSOR_SIZE


def main():
    # --- 1. Configuration ---
    # This should match the configuration of your trained model.
    # You might need to load this from a file or define it as you did for training.
    config = modelconfigs.config_of_name["b28c512nbt-mish"]
    pos_len = TENSOR_SIZE  # Example board size
    model_dir = Path(__file__).resolve().parent.parent / "models"
    onnx_file_path = model_dir / "model.onnx"
    checkpoint_path = model_dir / "model.pt"

    # --- 2. Load the Model ---
    print("Loading PyTorch model...")
    # Instantiate your original model
    pytorch_model = Model(config, pos_len)

    # Load your trained weights. If you don't have weights,
    # this will export a model with random initial weights.
    try:
        checkpoint = torch.load(checkpoint_path)
        state_dict = checkpoint["model_state_dict"]
        pytorch_model.load_state_dict(state_dict)
        print(f"Checkpoint loaded from {checkpoint_path}")
    except FileNotFoundError:
        print(
            "Warning: Failed to load checkpoint. Exporting model with random weights."
        )

    # Set the model to evaluation mode. This is CRUCIAL.
    pytorch_model.eval()
    # Move model to GPU for export, assuming you have one
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pytorch_model.to(device)
    print(f"Using device: {device}")

    # Wrap the model for inference to prune unused outputs
    inference_model = InferenceModel(pytorch_model)

    # --- 3. Create Dummy Inputs ---
    # Create dummy inputs with a representative shape.
    # The batch size, height, and width will be made dynamic.
    batch_size = 1
    num_bin_features = modelconfigs.get_num_bin_input_features(config)
    num_global_features = modelconfigs.get_num_global_input_features(config)

    dummy_input_spatial = torch.randn(
        batch_size, num_bin_features, pos_len, pos_len, requires_grad=False
    ).to(device)
    dummy_input_global = torch.randn(
        batch_size, num_global_features, requires_grad=False
    ).to(device)

    # --- 4. Export to ONNX ---
    print(f"Exporting model to {onnx_file_path}...")
    torch.onnx.export(
        inference_model,
        (dummy_input_spatial, dummy_input_global),
        onnx_file_path,
        export_params=True,
        opset_version=13,  # A reasonably modern opset version
        do_constant_folding=True,
        input_names=["input_spatial", "input_global"],
        output_names=["policy_logits", "value_logits"],
        dynamic_axes={
            "input_spatial": {0: "batch"},
            "input_global": {0: "batch"},
            "policy_logits": {0: "batch"},
            "value_logits": {0: "batch"},
        },
    )
    print("Export complete.")

    # --- 5. Verify the ONNX Model (Optional but Recommended) ---
    print("Verifying the ONNX model...")
    onnx_model = onnx.load(onnx_file_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model check passed.")

    # Test with ONNX Runtime
    ort_session = onnxruntime.InferenceSession(onnx_file_path)
    ort_inputs = {
        ort_session.get_inputs()[0].name: dummy_input_spatial.cpu().numpy(),
        ort_session.get_inputs()[1].name: dummy_input_global.cpu().numpy(),
    }
    ort_outs = ort_session.run(None, ort_inputs)

    # Compare PyTorch and ONNX Runtime outputs
    with torch.no_grad():
        torch_outs = inference_model(dummy_input_spatial, dummy_input_global)

    np.testing.assert_allclose(
        torch_outs[0].cpu().numpy(), ort_outs[0], rtol=1e-03, atol=1e-04
    )
    np.testing.assert_allclose(
        torch_outs[1].cpu().numpy(), ort_outs[1], rtol=1e-03, atol=1e-04
    )

    print("Verification successful: PyTorch and ONNX Runtime outputs match.")


if __name__ == "__main__":
    main()
