# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The HPU DeepSeek MTP layer adds its residual row by row.

On HPU the drafter's residual stream keeps the [tokens, 1, hidden] input shape while the MoE returns
[tokens, hidden]. Upstream's plain add broadcasts them to [tokens, tokens, hidden], which gives every token but the
first the first token's residual. The decoder layer here is a minimal stand-in with those shapes: a real one needs a
distributed vLLM config.
"""

import torch
from torch import nn
from vllm.model_executor.models import deepseek_mtp

import vllm_gaudi.models.deepseek_mtp as hpu_deepseek_mtp

HIDDEN = 3


class _DecoderLayer(nn.Module):
    """Returns the MoE output flat, [tokens, hidden], and the residual in the input's shape."""

    use_sequence_parallel_moe = False

    def forward(self, positions, hidden_states, residual):
        return hidden_states.reshape(-1, hidden_states.shape[-1]) * 10, hidden_states


class _EhProj(nn.Module):

    def forward(self, x):
        return x[..., :HIDDEN] + x[..., HIDDEN:]


def _mtp_layer():
    layer = deepseek_mtp.DeepSeekMultiTokenPredictorLayer.__new__(deepseek_mtp.DeepSeekMultiTokenPredictorLayer)
    nn.Module.__init__(layer)
    layer.enorm = nn.Identity()
    layer.hnorm = nn.Identity()
    layer.eh_proj = _EhProj()
    layer.mtp_block = _DecoderLayer()
    layer.shared_head = nn.Identity()
    return layer


def _inputs(num_tokens):
    # Positions are not 0, so no embedding is masked.
    positions = torch.arange(5, 5 + num_tokens).view(-1, 1)
    inputs_embeds = torch.arange(num_tokens * HIDDEN, dtype=torch.float32).view(num_tokens, 1, HIDDEN)
    previous_hidden_states = 100 + inputs_embeds
    return positions, previous_hidden_states, inputs_embeds


def test_hpu_forward_is_installed():
    assert deepseek_mtp.DeepSeekMultiTokenPredictorLayer.forward is hpu_deepseek_mtp._hpu_mtp_layer_forward


def test_each_token_keeps_its_own_residual():
    num_tokens = 4
    positions, previous_hidden_states, inputs_embeds = _inputs(num_tokens)
    hidden_states, next_step_hidden_states = _mtp_layer()(None, positions, previous_hidden_states, inputs_embeds)
    # eh_proj gives x = embeds + previous; the block adds 10 x to the residual x.
    expected = 11 * (inputs_embeds + previous_hidden_states)
    assert hidden_states.shape == (num_tokens, 1, HIDDEN)
    torch.testing.assert_close(hidden_states, expected)
    torch.testing.assert_close(next_step_hidden_states, expected)


def test_upstream_add_broadcasts_over_tokens():
    """The bug the HPU forward fixes: the upstream add returns tokens x tokens rows, and the proposer's flat row k
    (k < tokens) is the residual of token 0 plus the output of token k."""
    num_tokens = 4
    positions, previous_hidden_states, inputs_embeds = _inputs(num_tokens)
    layer = _mtp_layer()
    hidden_states, _ = hpu_deepseek_mtp._upstream_mtp_layer_forward(layer, None, positions, previous_hidden_states,
                                                                    inputs_embeds)
    assert hidden_states.shape == (num_tokens, num_tokens, HIDDEN)
    x = (inputs_embeds + previous_hidden_states).view(num_tokens, HIDDEN)
    flat = hidden_states.view(-1, HIDDEN)
    torch.testing.assert_close(flat[:num_tokens], x[0] + 10 * x)
