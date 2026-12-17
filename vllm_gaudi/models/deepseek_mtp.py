# SPDX-License-Identifier: Apache-2.0
"""HPU forward of the DeepSeek-family MTP layer (DeepSeek-V3/R1, DeepSeek-V3.2 and GLM-5.x DSA drafters)."""

import inspect

import torch
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.model_executor.models import deepseek_mtp

_upstream_mtp_layer_forward = deepseek_mtp.DeepSeekMultiTokenPredictorLayer.forward


def _hpu_mtp_layer_forward(
    self,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    previous_hidden_states: torch.Tensor,
    inputs_embeds: torch.Tensor | None = None,
    spec_step_index: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DeepSeekMultiTokenPredictorLayer.forward, adding the residual in its own shape.

    Models without flatten_input give the drafter [tokens, 1] ids and [tokens, 1, hidden] target states, so the
    layer's residual stream is [tokens, 1, hidden], while DeepseekV2MoE returns [tokens, hidden]. The decoder layer's
    norms add the two in the residual's shape (HPURMSNorm), but upstream ends this layer with a plain
    ``residual + hidden_states``, which broadcasts them to [tokens, tokens, hidden]. Row k of the flattened result is
    then the residual of token 0 plus the output of token k, so every draft but the first token's is built on another
    token's residual stream.
    """
    assert inputs_embeds is not None
    # masking inputs at position 0, as not needed by MTP
    inputs_embeds = torch.where(positions.unsqueeze(-1) == 0, 0, inputs_embeds)
    inputs_embeds = self.enorm(inputs_embeds)
    previous_hidden_states = self.hnorm(previous_hidden_states)

    hidden_states = self.eh_proj(torch.cat([inputs_embeds, previous_hidden_states], dim=-1))

    hidden_states, residual = self.mtp_block(
        positions=positions,
        hidden_states=hidden_states,
        residual=None,
    )
    hidden_states = residual + hidden_states.reshape(residual.shape)  # pre-final-norm (logits hidden)
    if self.mtp_block.use_sequence_parallel_moe:
        hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
        hidden_states = hidden_states[:positions.shape[0]]
    # Recycle the post-final-norm hidden into the next draft step; compute_logits applies shared_head to the
    # pre-norm element, so the logits and the recycle each get one final norm.
    return hidden_states, self.shared_head(hidden_states)


def _upstream_adds_residual_unshaped() -> bool:
    """Whether upstream still ends the layer with the plain add this forward replaces."""
    try:
        source = inspect.getsource(_upstream_mtp_layer_forward)
    except (OSError, TypeError):
        return False
    return "hidden_states = residual + hidden_states" in source and "self.shared_head(hidden_states)" in source


if _upstream_adds_residual_unshaped():
    deepseek_mtp.DeepSeekMultiTokenPredictorLayer.forward = _hpu_mtp_layer_forward
