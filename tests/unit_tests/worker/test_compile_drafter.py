# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for compiling the speculative decoding drafter (HPUModelRunner._maybe_compile_drafter).

MTP drafters keep their layers in an nn.ModuleDict, which the target's regional
compilation does not treat as regions, and hold the target's embedding before it
was compiled. Mamba2 hybrids always compile both; other drafters do with
compile_drafter (VLLM_HPU_COMPILE_DRAFTER), on by default for GLM-5.2.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_gaudi.extension.config import Config
from vllm_gaudi.extension.features import get_features
from vllm_gaudi.v1.worker import hpu_model_runner
from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner


def _compile_drafter(**values):
    values.setdefault("bridge_mode", "eager")
    feature_values, feature_flags = get_features()
    return Config(feature_values, feature_flags, **values).get('compile_drafter')


@pytest.mark.parametrize("model_type, enabled", [
    ("glm_moe_dsa", True),
    ("deepseek_v3", False),
    ("nemotron_h", False),
    ("llama", False),
])
def test_compile_drafter_default(model_type, enabled):
    assert _compile_drafter(model_type=model_type) is enabled


@pytest.mark.parametrize("model_type, override", [("glm_moe_dsa", False), ("deepseek_v3", True)])
def test_compile_drafter_env_override(model_type, override):
    assert _compile_drafter(model_type=model_type, VLLM_HPU_COMPILE_DRAFTER=override) is override


class _Embedding(torch.nn.Embedding):
    """Stands in for VocabParallelEmbedding, which needs a tensor parallel group."""


def _mtp_drafter():
    """A DeepSeek-style MTP drafter: DeepSeekMTP.model holds the layers and the shared embedding."""
    predictor = torch.nn.Module()
    predictor.layers = torch.nn.ModuleDict({"78": torch.nn.Linear(4, 4)})
    predictor.embed_tokens = _Embedding(8, 4)
    drafter = torch.nn.Module()
    drafter.model = predictor
    return drafter


def _compiled_regions(monkeypatch, compile_drafter, mamba_spec_decode=False, drafter=None, enforce_eager=False):
    monkeypatch.setattr(hpu_model_runner, "VocabParallelEmbedding", _Embedding)
    monkeypatch.setattr(hpu_model_runner, "get_config", lambda: SimpleNamespace(compile_drafter=compile_drafter))
    monkeypatch.setattr(hpu_model_runner, "is_fake_hpu", lambda: False)
    monkeypatch.setattr(hpu_model_runner, "htorch",
                        SimpleNamespace(utils=SimpleNamespace(internal=SimpleNamespace(is_lazy=lambda: False))))
    runner = SimpleNamespace(_mamba_spec_decode=mamba_spec_decode,
                             vllm_config=SimpleNamespace(model_config=SimpleNamespace(enforce_eager=enforce_eager)))
    if drafter is not None:
        runner.drafter = SimpleNamespace(model=drafter)
    regions = []
    runner._compile_region = lambda parent, name, module: regions.append(name)
    HPUModelRunner._maybe_compile_drafter(runner)
    return regions


def test_compile_drafter_compiles_the_mtp_layers_and_the_shared_embedding(monkeypatch):
    assert _compiled_regions(monkeypatch, compile_drafter=True, drafter=_mtp_drafter()) == ["78", "embed_tokens"]


def test_drafter_runs_eagerly_without_compile_drafter(monkeypatch):
    assert _compiled_regions(monkeypatch, compile_drafter=False, drafter=_mtp_drafter()) == []


def test_mamba2_hybrid_drafter_is_compiled_without_compile_drafter(monkeypatch):
    regions = _compiled_regions(monkeypatch, compile_drafter=False, mamba_spec_decode=True, drafter=_mtp_drafter())
    assert regions == ["78", "embed_tokens"]


def test_compile_drafter_without_speculative_decoding(monkeypatch):
    # GLM-5.2 enables compile_drafter by default, also when the runner has no drafter.
    assert _compiled_regions(monkeypatch, compile_drafter=True) == []


def test_compile_drafter_with_enforce_eager(monkeypatch):
    assert _compiled_regions(monkeypatch, compile_drafter=True, drafter=_mtp_drafter(), enforce_eager=True) == []
