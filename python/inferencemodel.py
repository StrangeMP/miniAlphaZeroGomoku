import torch
import torch.nn as nn
from model_pytorch import Model

BOARD_SIZE = 15
TENSOR_SIZE = 15


class InferenceModel(nn.Module):
    """
    A wrapper for the original Model class that prunes the outputs
    to only what is needed for inference. The ONNX exporter will
    automatically perform dead code elimination on the unused branches.
    """

    def __init__(self, trained_model: Model):
        super().__init__()
        self.model = trained_model

    def forward(self, input_spatial, input_global):
        # The original model returns a tuple of tuples of outputs.
        # [0] selects the main head's outputs.
        main_head_outputs = self.model(input_spatial, input_global)[0]

        # Unpack all outputs from the main head
        (
            out_policy,
            out_value,
            _out_miscvalue,
            _out_moremiscvalue,
            _out_ownership,
            _out_scoring,
            _out_futurepos,
            _out_seki,
            _out_scorebelief_logprobs,
        ) = main_head_outputs

        # Keep the primary policy channel and discard the final pass-move entry.
        out_policy = out_policy[:, 0:1, :-1]

        # Convert board policy and value logits to probabilities.
        out_policy = torch.nn.functional.softmax(
            out_policy - out_policy.max(dim=2, keepdim=True).values,
            dim=2,
        )
        out_value = torch.nn.functional.softmax(
            out_value - out_value.max(dim=1, keepdim=True).values, dim=1
        )

        win_prob = out_value[:, 0]
        loss_prob = out_value[:, 1]

        out_value = win_prob - loss_prob

        # Return board-move policy probabilities and the value head output
        return out_policy, out_value
