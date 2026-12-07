# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.hy_v4_flash.config import uses_npu_fp32_head
from vllm_ascend.ops.vocab_parallel_embedding import AscendLogitsProcessor


@pytest.mark.parametrize("shape,with_bias", [((1, 2048), False), ((2, 6, 2048), True)])
def test_standalone_head_matches_fp32_projection(monkeypatch, shape, with_bias):
    if not torch.npu.is_available() or not is_950():
        pytest.skip("Requires Ascend 950")
    processor = Mock(spec=AscendLogitsProcessor, head_dtype=torch.float32)
    processor.use_npu_fp32_head = uses_npu_fp32_head(SimpleNamespace(kv_transfer_config=None))
    # Bounded, exactly representable dot products also let us check tied logits.
    rng = torch.Generator().manual_seed(951)

    def values(size):
        return torch.randint(-8, 9, size, generator=rng).to(device="npu", dtype=torch.bfloat16) / 8

    hidden = values(shape)
    weight = values((4096, shape[-1]))
    head = SimpleNamespace(weight=weight, quant_method=UnquantizedEmbeddingMethod())
    bias = values((weight.shape[0],)) if with_bias else None
    expected = torch.nn.functional.linear(hidden.float(), weight.float(), bias.float() if with_bias else None)
    monkeypatch.setattr(LogitsProcessor, "_apply_head", Mock(side_effect=AssertionError("Unexpected FP32 cast path")))
    actual = AscendLogitsProcessor._apply_head(processor, head, hidden, bias)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(actual.argmax(dim=-1), expected.argmax(dim=-1))
