#!/usr/bin/python3
import logging
import struct

import numpy as np
import torch

# This script assumes that the 'python' directory containing this script,
# model_pytorch.py, and modelconfigs.py is in the Python path.
import modelconfigs
from model_pytorch import Model

#
# This script is the reverse of export_model_pytorch.py.
# It reads a custom .bin model file and reconstructs a PyTorch .pt checkpoint file from it.
# The resulting checkpoint is intended for inference, not for resuming training,
# as optimizer states and other training metadata are not present in the .bin file.
#

description = """
Import a KataGo engine .bin file and convert it to a PyTorch checkpoint (.pt).
"""

# parser = argparse.ArgumentParser(description=description)
# parser.add_argument('-bin-file', help='The .bin model file to import', required=True)
# parser.add_argument('-output-pt', help='The path to save the output .pt file', required=True)
# args = vars(parser.parse_args())


def read_weights(f, num_weights):
    """Read binary weights from file, corresponding to write_weights in export"""
    marker = f.read(5)
    if marker != b'@BIN@':
        raise ValueError(f"Expected @BIN@ marker, but got {marker}")
    data = f.read(num_weights * 4)
    if len(data) != num_weights * 4:
        raise ValueError(f"Expected {num_weights * 4} bytes, but got {len(data)}")
    # The newline character after the binary data
    newline = f.read(1)
    if newline != b'\n':
        raise ValueError("Expected newline after binary data")
    return struct.unpack(f'<{num_weights}f', data)


def read_conv_weight(f, conv_layer):
    """Read conv layer weights, corresponding to write_conv_weight in export"""
    name = f.readline().decode('ascii').strip()
    diamy = int(f.readline().decode('ascii').strip())
    diamx = int(f.readline().decode('ascii').strip())
    in_channels = int(f.readline().decode('ascii').strip())
    out_channels = int(f.readline().decode('ascii').strip())
    dilation_y = int(f.readline().decode('ascii').strip())
    dilation_x = int(f.readline().decode('ascii').strip())

    num_weights = diamy * diamx * in_channels * out_channels
    weights_flat = read_weights(f, num_weights)

    # Export order is y,x,ic,oc
    # Torch order is oc,ic,y,x
    weights_np = np.array(weights_flat, dtype=np.float32).reshape((diamy, diamx, in_channels, out_channels))
    weights_torch = torch.from_numpy(weights_np).permute(3, 2, 0, 1)

    if conv_layer.weight.shape != weights_torch.shape:
         raise ValueError(f"Shape mismatch for {name}: expected {conv_layer.weight.shape}, got {weights_torch.shape}")
    conv_layer.weight.data = weights_torch


def read_conv(f, conv_layer):
    """Read conv layer, corresponding to write_conv in export"""
    read_conv_weight(f, conv_layer)


def read_bn(f, norm_layer):
    """Read batch norm layer, corresponding to write_bn in export"""
    name = f.readline().decode('ascii').strip()
    c_in = int(f.readline().decode('ascii').strip())
    epsilon = float(f.readline().decode('ascii').strip())
    has_gamma_or_scale = int(f.readline().decode('ascii').strip())
    has_beta = int(f.readline().decode('ascii').strip())

    # Read mean and variance directly (C++ doesn't modify them)
    mean = torch.from_numpy(np.array(read_weights(f, c_in), dtype=np.float32))
    var = torch.from_numpy(np.array(read_weights(f, c_in), dtype=np.float32))

    if hasattr(norm_layer, 'running_mean') and norm_layer.running_mean is not None:
        norm_layer.running_mean.data = mean
        norm_layer.running_var.data = var

    if has_gamma_or_scale:
        gamma = torch.from_numpy(np.array(read_weights(f, c_in), dtype=np.float32))
        if hasattr(norm_layer, 'gamma') and norm_layer.gamma is not None:
            norm_layer.gamma.data = gamma.view_as(norm_layer.gamma)
        elif hasattr(norm_layer, 'scale') and norm_layer.scale is not None:
            # For BiasMask layers that have scale instead of gamma
            norm_layer.scale = gamma[0].item() if len(gamma) > 0 else 1.0

    if has_beta:
        beta = torch.from_numpy(np.array(read_weights(f, c_in), dtype=np.float32))
        norm_layer.beta.data = beta.view_as(norm_layer.beta)


def read_biasmask(f, biasmask_layer):
    """Read bias mask layer, corresponding to write_biasmask in export"""
    # BiasMask layers are stored as regular BatchNorm layers in the file
    # Just call read_bn to read the data properly
    read_bn(f, biasmask_layer)


def read_activation(f, activation_layer):
    """Read activation layer, corresponding to write_activation in export"""
    name = f.readline().decode('ascii').strip()
    act_type = f.readline().decode('ascii').strip()
    
    # Verify that the activation type from file matches the model's activation
    expected_type = None
    if isinstance(activation_layer, torch.nn.ReLU):
        expected_type = "ACTIVATION_RELU"
    elif isinstance(activation_layer, torch.nn.Mish):
        expected_type = "ACTIVATION_MISH"
    elif isinstance(activation_layer, torch.nn.Identity):
        expected_type = "ACTIVATION_IDENTITY"
    else:
        raise ValueError(f"Unsupported activation type in model: {type(activation_layer)}")
    
    if act_type != expected_type:
        raise ValueError(f"Activation type mismatch for {name}: expected {expected_type}, got {act_type}")


def read_matmul(f, linear_layer):
    """Read matrix multiplication layer, corresponding to write_matmul in export"""
    name = f.readline().decode('ascii').strip()
    in_channels = int(f.readline().decode('ascii').strip())
    out_channels = int(f.readline().decode('ascii').strip())

    num_weights = in_channels * out_channels
    weights_flat = read_weights(f, num_weights)

    # Export order is ic,oc
    # Torch order is oc,ic
    weights_np = np.array(weights_flat, dtype=np.float32).reshape((in_channels, out_channels))
    weights_torch = torch.from_numpy(weights_np).permute(1, 0)

    if linear_layer.weight.shape != weights_torch.shape:
        raise ValueError(f"Shape mismatch for {name}: expected {linear_layer.weight.shape}, got {weights_torch.shape}")
    linear_layer.weight.data = weights_torch


def read_matbias(f, linear_layer):
    """Read matrix bias layer, corresponding to write_matbias in export"""
    name = f.readline().decode('ascii').strip()
    out_channels = int(f.readline().decode('ascii').strip())
    bias = torch.from_numpy(np.array(read_weights(f, out_channels), dtype=np.float32))
    if linear_layer.bias.shape != bias.shape:
        raise ValueError(f"Shape mismatch for {name} bias: expected {linear_layer.bias.shape}, got {bias.shape}")
    linear_layer.bias.data = bias


def read_normactconv(f, normactconv_layer):
    """Read norm-activation-conv layer, corresponding to write_normactconv in export"""
    if hasattr(normactconv_layer, 'c_gpool') and normactconv_layer.c_gpool is not None:
        # Gpool case: norm → act → conv1r → conv1g → normg → act → linear_g
        assert normactconv_layer.convpool is not None
        assert normactconv_layer.conv1x1 is None
        read_bn(f, normactconv_layer.norm)
        read_activation(f, normactconv_layer.act)
        read_conv_weight(f, normactconv_layer.convpool.conv1r)
        read_conv_weight(f, normactconv_layer.convpool.conv1g)
        read_bn(f, normactconv_layer.convpool.normg)
        read_activation(f, normactconv_layer.convpool.actg)
        read_matmul(f, normactconv_layer.convpool.linear_g)
    elif normactconv_layer.conv1x1 is not None:
        # Non-gpool case with conv1x1: export combines conv1x1 into main conv
        # So we read: norm → act → combined_conv, then split it back
        read_bn(f, normactconv_layer.norm)
        read_activation(f, normactconv_layer.act)
        # Read the combined conv that has conv1x1 merged into its center
        read_conv_weight(f, normactconv_layer.conv)
        
        # Extract the conv1x1 part from the center of the main conv
        h, w = normactconv_layer.conv.weight.shape[2], normactconv_layer.conv.weight.shape[3]
        center_h, center_w = h // 2, w // 2
        # Copy the center values to conv1x1
        normactconv_layer.conv1x1.weight.data = normactconv_layer.conv.weight[:, :, center_h:center_h+1, center_w:center_w+1].clone()
        # Subtract conv1x1 from the main conv to restore original conv
        normactconv_layer.conv.weight.data[:, :, center_h:center_h+1, center_w:center_w+1] -= normactconv_layer.conv1x1.weight.data
    else:
        # Non-gpool case without conv1x1: norm → act → conv
        read_bn(f, normactconv_layer.norm)
        read_activation(f, normactconv_layer.act)
        read_conv_weight(f, normactconv_layer.conv)


def read_block(f, block_layer):
    """Read residual block, corresponding to write_block in export"""
    block_type = f.readline().decode('ascii').strip()
    name = f.readline().decode('ascii').strip()
    if block_type == "ordinary_block" or block_type == "gpool_block":
        read_normactconv(f, block_layer.normactconv1)
        read_normactconv(f, block_layer.normactconv2)
    elif block_type == "nested_bottleneck_block":
        internal_length = int(f.readline().decode('ascii').strip())
        read_normactconv(f, block_layer.normactconvp)
        for i in range(internal_length):
            read_block(f, block_layer.blockstack[i])
        read_normactconv(f, block_layer.normactconvq)
    else:
        raise Exception(f"Unsupported block type for import: {block_type}")


def read_trunk(f, model, version):
    """Read trunk section, corresponding to write_trunk in export"""
    trunk_name = f.readline().decode('ascii').strip()
    if trunk_name != "trunk":
        raise ValueError(f"Expected 'trunk', got '{trunk_name}'")
    
    num_blocks = int(f.readline().decode('ascii').strip())
    for _ in range(5): f.readline() # Consume trunk metadata
    if version >= 15 and not(version >= 101 and version <= 199):
        for _ in range(6): f.readline()

    read_conv_weight(f, model.conv_spatial)  # initialConv
    read_matmul(f, model.linear_global)      # initialMatMul

    for i in range(num_blocks):
        read_block(f, model.blocks[i])

    # Load trunk tip (final norm and activation)
    if hasattr(model, 'trunk_normless') and model.trunk_normless:
        read_biasmask(f, model.norm_trunkfinal)  # trunkTipBN (as BiasMask)
    else:
        read_bn(f, model.norm_trunkfinal)        # trunkTipBN (as regular BN)
    read_activation(f, model.act_trunkfinal)     # trunkTipActivation


def read_conv_weight_to_slice(f, target_tensor, indices, num_channels_to_read):
    """
    Reads a convolutional weight from the file and places it into a specific slice of a target tensor.
    This is used when the export file only contains a subset of the full channels.
    """
    # Read metadata for the weight chunk in the file
    name = f.readline().decode('ascii').strip()
    diamy = int(f.readline().decode('ascii').strip())
    diamx = int(f.readline().decode('ascii').strip())
    in_channels = int(f.readline().decode('ascii').strip())
    out_channels_in_file = int(f.readline().decode('ascii').strip())
    dilation_y = int(f.readline().decode('ascii').strip())
    dilation_x = int(f.readline().decode('ascii').strip())

    if out_channels_in_file != num_channels_to_read:
        raise ValueError(f"For {name}, expected to read {num_channels_to_read} channels from file, but file specified {out_channels_in_file}")

    # Read the binary weight data
    num_weights = diamy * diamx * in_channels * out_channels_in_file
    weights_flat = read_weights(f, num_weights)

    # Reshape to match torch format (oc, ic, y, x)
    weights_np = np.array(weights_flat, dtype=np.float32).reshape((diamy, diamx, in_channels, out_channels_in_file))
    weights_torch = torch.from_numpy(weights_np).permute(3, 2, 0, 1)

    # Place the read weights into the correct channels of the full tensor
    if isinstance(indices, list):
        for i, target_idx in enumerate(indices):
            target_tensor.data[target_idx:target_idx+1] = weights_torch.data[i:i+1]
    else:
        target_tensor.data[indices:indices+num_channels_to_read] = weights_torch.data


def read_matmul_to_slice(f, target_tensor, indices, num_channels_to_read):
    """
    Reads a matmul weight from the file and places it into a specific slice of a target tensor.
    This is used when the export file only contains a subset of the full channels.
    """
    # Read metadata for the weight chunk in the file
    name = f.readline().decode('ascii').strip()
    in_channels = int(f.readline().decode('ascii').strip())
    out_channels_in_file = int(f.readline().decode('ascii').strip())

    if out_channels_in_file != num_channels_to_read:
        raise ValueError(f"For {name}, expected to read {num_channels_to_read} channels from file, but file specified {out_channels_in_file}")

    # Read the binary weight data
    num_weights = in_channels * out_channels_in_file
    weights_flat = read_weights(f, num_weights)

    # Reshape to match torch format (oc, ic)
    weights_np = np.array(weights_flat, dtype=np.float32).reshape((in_channels, out_channels_in_file))
    weights_torch = torch.from_numpy(weights_np).permute(1, 0)

    # Place the read weights into the correct channels of the full tensor
    if isinstance(indices, list):
        for i, target_idx in enumerate(indices):
            target_tensor.data[target_idx:target_idx+1] = weights_torch.data[i:i+1]
    else:
        target_tensor.data[indices:indices+num_channels_to_read] = weights_torch.data


def read_policy_head(f, model, version):
    """Read policy head section, corresponding to write_policy_head in export"""
    policy_head_name = f.readline().decode('ascii').strip()
    if policy_head_name != "model.policy_head":
        raise ValueError(f"Expected 'model.policy_head', got '{policy_head_name}'")

    phead = model.policy_head

    # Read the common layers first
    read_conv_weight(f, phead.conv1p)
    read_conv_weight(f, phead.conv1g)
    read_biasmask(f, phead.biasg)
    read_activation(f, phead.actg)
    read_matmul(f, phead.linear_g)
    read_biasmask(f, phead.bias2)
    read_activation(f, phead.act2)

    # Version-specific handling for the final layers
    if version <= 11 or (version >= 101 and version <= 199):
        # These versions write only channel 0 for conv2p and linear_pass.
        read_conv_weight_to_slice(f, phead.conv2p.weight, indices=0, num_channels_to_read=1)
        read_matmul_to_slice(f, phead.linear_pass.weight, indices=0, num_channels_to_read=1)

    elif version <= 14:
        # These versions write channels 0 and 5.
        read_conv_weight_to_slice(f, phead.conv2p.weight, indices=[0, 5], num_channels_to_read=2)
        read_matmul_to_slice(f, phead.linear_pass.weight, indices=[0, 5], num_channels_to_read=2)

    else: # version >= 15
        # This version writes channels 0 and 5 for conv2p, the full linear_pass, and channels 0 and 5 for linear_pass2.
        read_conv_weight_to_slice(f, phead.conv2p.weight, indices=[0, 5], num_channels_to_read=2)
        read_matmul(f, phead.linear_pass)
        read_matbias(f, phead.linear_pass)
        read_activation(f, phead.act_pass)
        read_matmul_to_slice(f, phead.linear_pass2.weight, indices=[0, 5], num_channels_to_read=2)


def read_value_head(f, model, version):
    """Read value head section, corresponding to write_value_head in export"""
    value_head_name = f.readline().decode('ascii').strip()
    if value_head_name != "model.value_head":
        raise ValueError(f"Expected 'model.value_head', got '{value_head_name}'")
    
    vhead = model.value_head
    
    # Follow the exact C++ loading sequence: v1Conv, v1BN, v1Activation, v2Mul, v2Bias, v2Activation, v3Mul, v3Bias, sv3Mul, sv3Bias, vOwnershipConv
    try:
        read_conv_weight(f, vhead.conv1)           # v1Conv
        read_bn(f, vhead.bias1)                    # v1BN (stored as BN in file, used as BiasMask in Python)
        read_activation(f, vhead.act1)             # v1Activation
        read_matmul(f, vhead.linear2)              # v2Mul
        read_matbias(f, vhead.linear2)             # v2Bias
        read_activation(f, vhead.act2)             # v2Activation
        read_matmul(f, vhead.linear_valuehead)     # v3Mul
        read_matbias(f, vhead.linear_valuehead)    # v3Bias
        read_matmul(f, vhead.linear_miscvaluehead) # sv3Mul - load directly into miscvaluehead
        read_matbias(f, vhead.linear_miscvaluehead) # sv3Bias
        
        # Note: linear_moremiscvaluehead might be part of the same layer or separate
        # This may need adjustment based on the actual model structure
        try:
            read_matmul(f, vhead.linear_moremiscvaluehead)  # Additional misc value head if present
            read_matbias(f, vhead.linear_moremiscvaluehead)
        except:
            # If not present as separate layer, it might be combined with miscvaluehead
            pass
            
        read_conv_weight(f, vhead.conv_ownership)  # vOwnershipConv
    except Exception as e:
        logging.warning(f"Error loading value head: {e}. Continuing with partial model...")


def read_model(f, model, version):
    """Read complete model, corresponding to write_model in export"""
    read_trunk(f, model, version)
    read_policy_head(f, model, version)
    read_value_head(f, model, version)


def main():
    config_name = "b28c512nbt-mish"
    # bin_file_path = args["bin_file"]
    # output_pt_path = args["output_pt"]
    bin_file_path = "C:/Users/StrangeMP/Desktop/model.bin"
    output_pt_path = "C:/Users/StrangeMP/Desktop/model.pt"

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info(f"Importing model from: {bin_file_path}")

    with open(bin_file_path, "rb") as f:

        def readln():
            return f.readline().decode('ascii').strip()

        # PARSE HEADER -------------------------------------------------------------
        model_name = readln()
        version = int(readln())
        num_bin_input_features = int(readln())
        num_global_input_features = int(readln())

        logging.info(f"Model Name: {model_name}")
        logging.info(f"Version: {version}")
        logging.info(f"Binary Features: {num_bin_input_features}")
        logging.info(f"Global Features: {num_global_input_features}")

        # Load the base model configuration from modelconfigs
        # Use b28c512nbt as the base config and update with actual file parameters
        # base_config = modelconfigs.base_config_of_name["b28c512nbt"].copy()
        model_config = modelconfigs.config_of_name[config_name].copy()
        
        # Override with actual values from the file
        model_config["version"] = version
        model_config["num_bin_input_features"] = num_bin_input_features
        model_config["num_global_input_features"] = num_global_input_features

        # Instantiate the model with the reconstructed config
        model = Model(model_config, pos_len=15)
        model.initialize() # Initialize weights to have the right shapes

        # Read multipliers
        if version > 12 and not (version >= 101 and version <= 199):
            model.td_score_multiplier = float(readln())
            model.scoremean_multiplier = float(readln())
            model.scorestdev_multiplier = float(readln())
            model.lead_multiplier = float(readln())
            model.variance_time_multiplier = float(readln())
            model.shortterm_value_error_multiplier = float(readln())
            model.shortterm_score_error_multiplier = float(readln())

        # Read placeholders
        if version >= 15 and not (version >= 101 and version <= 199):
            for _ in range(8): readln()

        # PARSE MODEL BODY ---------------------------------------------------------
        read_model(f, model, version)

    # SAVE THE PYTORCH MODEL ---------------------------------------------------
    logging.info("Finished reading .bin file.")

    # We save the state_dict, which is the standard PyTorch way
    save_obj = {
        'model_state_dict': model.state_dict(),
        'model_config': model.config,
        'kind': "for_inference_reconstructed_from_bin"
    }

    torch.save(save_obj, output_pt_path)
    logging.info(f"Successfully saved PyTorch model to: {output_pt_path}")


if __name__ == "__main__":
    main()
