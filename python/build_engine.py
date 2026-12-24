import tensorrt as trt
import argparse
import os
from pathlib import Path

# A simple logger class for TensorRT messages
class Logger(trt.ILogger):
    def __init__(self, min_severity=trt.Logger.Severity.INFO):
        super().__init__()
        self.min_severity = min_severity

    def log(self, severity, msg):
        # We can suppress messages below a certain severity.
        # For debugging build errors, it's useful to see all messages.
        if severity >= self.min_severity:
            # The message can contain color codes, so we print it directly
            print(msg)

def build_engine(onnx_file_path, engine_file_path, precision, max_batch_size):
    """
    Builds a TensorRT engine from an ONNX file.
    """
    # For debugging, set the logger to be verbose.
    # This will print detailed information about the build process.
    TRT_LOGGER = Logger(trt.Logger.Severity.VERBOSE)

    # 1. Create a builder, network, and parser
    # The EXPLICIT_BATCH flag is required for ONNX models
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    # 2. Configure the builder
    config = builder.create_builder_config()
    # Set the maximum workspace size. This is the amount of GPU memory
    # that TensorRT can use for temporary layers during optimization.
    # 1GB is a reasonable default.
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30) # 1GB

    # Set the desired precision
    if precision == 'fp16':
        if builder.platform_has_fast_fp16:
            print("Building engine with FP16 precision.")
            config.set_flag(trt.BuilderFlag.FP16)
            config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        else:
            print("Warning: FP16 is not supported on this platform. Building with FP32 instead.")
    elif precision == 'int8':
        # Note: INT8 calibration requires a calibration dataset and is a more complex process.
        # This script does not include a full calibration implementation.
        # It serves as a placeholder for how you would enable it.
        if builder.platform_has_fast_int8:
            print("Building engine with INT8 precision. (Requires a calibration dataset - not implemented here)")
            config.set_flag(trt.BuilderFlag.INT8)
            # You would need to provide a calibrator here:
            # config.int8_calibrator = MyCalibrator(calibration_data)
        else:
            print("Warning: INT8 is not supported on this platform. Building with FP32 instead.")
    else:
        print("Building engine with FP32 precision.")

    # 3. Parse the ONNX model
    print(f"Loading ONNX file from: {onnx_file_path}")
    if not os.path.exists(onnx_file_path):
        print(f"Error: ONNX file not found at {onnx_file_path}")
        return None

    with open(onnx_file_path, 'rb') as model:
        print("Parsing ONNX model...")
        if not parser.parse(model.read()):
            print("ERROR: Failed to parse the ONNX file.")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None
    
    print("ONNX model parsed successfully.")

    if precision == 'fp16' and builder.platform_has_fast_fp16:
        constrained_layers = 0
        preserved_fp32_casts = 0
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            float_outputs = [
                output_index
                for output_index in range(layer.num_outputs)
                if layer.get_output(output_index).dtype == trt.float32
            ]
            if not float_outputs or layer.type == trt.LayerType.CONSTANT:
                continue
            if layer.type == trt.LayerType.CAST:
                # Preserve explicit FP32 casts used by KataGo's pooling reductions.
                preserved_fp32_casts += 1
                continue

            layer.precision = trt.float16
            for output_index in float_outputs:
                layer.set_output_type(output_index, trt.float16)
            constrained_layers += 1

        print(
            f"Constrained {constrained_layers} layers to FP16; "
            f"preserved {preserved_fp32_casts} explicit FP32 casts."
        )

    # For models with dynamic batch size, we need to set an optimization profile
    profile = builder.create_optimization_profile()
    
    # Get input tensor details from the parsed network to make this script robust
    input_spatial_tensor = network.get_input(0)
    input_global_tensor = network.get_input(1)

    input_spatial_name = input_spatial_tensor.name
    input_global_name = input_global_tensor.name

    # Read shapes directly from the model to avoid hardcoding
    spatial_shape = input_spatial_tensor.shape
    global_shape = input_global_tensor.shape

    # The shape from the ONNX model will have -1 for dynamic axes.
    # We need to provide concrete min, opt, and max shapes for the profile.
    # (N, C, H, W)
    spatial_min_shape = (1, spatial_shape[1], spatial_shape[2], spatial_shape[3])
    spatial_opt_shape = (max_batch_size, spatial_shape[1], spatial_shape[2], spatial_shape[3])
    spatial_max_shape = (max_batch_size, spatial_shape[1], spatial_shape[2], spatial_shape[3])

    # (N, C)
    global_min_shape = (1, global_shape[1])
    global_opt_shape = (max_batch_size, global_shape[1])
    global_max_shape = (max_batch_size, global_shape[1])

    print(f"Setting optimization profile for '{input_spatial_name}' with shapes: MIN={spatial_min_shape}, OPT={spatial_opt_shape}, MAX={spatial_max_shape}")
    profile.set_shape(input_spatial_name, spatial_min_shape, spatial_opt_shape, spatial_max_shape)

    print(f"Setting optimization profile for '{input_global_name}' with shapes: MIN={global_min_shape}, OPT={global_opt_shape}, MAX={global_max_shape}")
    profile.set_shape(input_global_name, global_min_shape, global_opt_shape, global_max_shape)

    config.add_optimization_profile(profile)

    # 4. Build and serialize the engine
    print("Building TensorRT engine... (This may take a few minutes)")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        print("ERROR: Failed to build the engine.")
        return None

    print("Engine built successfully.")

    # 5. Save the engine to a file
    with open(engine_file_path, "wb") as f:
        f.write(serialized_engine)
    print(f"TensorRT engine saved to: {engine_file_path}")

    return serialized_engine

if __name__ == '__main__':
    # Set parameters using variables instead of command line arguments
    model_dir = Path(__file__).resolve().parent.parent / "models"
    onnx_file_path = model_dir / "model.onnx"
    precision = "fp32"
    engine_file_path = model_dir / ("engine_" + precision + ".trt")
    max_batch_size = 32
    
    build_engine(onnx_file_path, engine_file_path, precision, max_batch_size)
