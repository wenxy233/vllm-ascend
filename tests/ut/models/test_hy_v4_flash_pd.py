# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from vllm import envs
from vllm.config import CUDAGraphMode, KVTransferConfig, ParallelConfig, SpeculativeConfig
from vllm.model_executor.models import utils as model_utils
from vllm.model_executor.models.interfaces import SupportsMRoPE

from vllm_ascend.models.hy_v4_flash import config as flash_config
from vllm_ascend.models.hy_v4_flash import model

DFLY_SOURCES = [25, 29, 33, 37, 41]


@pytest.mark.parametrize("on_950", [False, True])
@pytest.mark.parametrize("role", [None, "kv_consumer", "kv_producer", "kv_both"])
def test_fp32_head_serving_roles(monkeypatch, role, on_950):
    monkeypatch.setattr(flash_config, "is_950", lambda: on_950)
    transfer = None if role is None else SimpleNamespace(kv_role=role)
    assert flash_config.uses_npu_fp32_head(SimpleNamespace(kv_transfer_config=transfer)) == (
        on_950 and role in (None, "kv_consumer")
    )


@pytest.fixture
def flash_runtime(monkeypatch):
    text = SimpleNamespace(
        validate_flash_config=lambda: None,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        engram_layer_ids=[],
        enable_ihc=True,
        learnable_sink=True,
        gated_mla=True,
        gating_type="elementwise",
        swa_qk_rope_head_dim=64,
        num_attention_heads=32,
        swa_num_attention_heads=64,
    )
    monkeypatch.setattr(model, "get_ascend_config", lambda: SimpleNamespace(enable_fused_mc2=0))
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text, dtype=torch.bfloat16, quantization=None, enforce_eager=True),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=2,
            use_sequence_parallel_moe=False,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_eplb=False,
            enable_dbo=False,
            tensor_parallel_size=2,
            data_parallel_size=1,
        ),
        use_v2_model_runner=True,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        speculative_config=None,
        kv_transfer_config=None,
        lora_config=None,
    )


@pytest.mark.parametrize("tp,pp,dp", [(4, 1, 1), (1, 1, 4), (2, 2, 1), (4, 2, 1), (2, 4, 1)])
@pytest.mark.parametrize(
    "connector,layerwise", [("MooncakeConnectorV2", False), ("MooncakeConnectorV2", True), ("Other", False)]
)
def test_flash_pd_accepts_only_whole_request_pull(flash_runtime, tp, pp, dp, connector, layerwise):
    config = flash_runtime
    config.parallel_config.tensor_parallel_size = tp
    config.parallel_config.pipeline_parallel_size = pp
    config.parallel_config.data_parallel_size = dp
    config.kv_transfer_config = KVTransferConfig(
        kv_connector=connector,
        kv_role="kv_producer" if dp == 1 else "kv_consumer",
        kv_connector_extra_config={"use_layerwise": layerwise},
    )
    if connector == "MooncakeConnectorV2" and not layerwise:
        model.validate_runtime(config)
    else:
        with pytest.raises(ValueError, match="pull mode"):
            model.validate_runtime(config)


@pytest.mark.parametrize("role", [None, "kv_consumer", "kv_producer", "kv_both"])
@pytest.mark.parametrize("method", [None, "dfly", "mtp"])
def test_pipeline_decode_roles(flash_runtime, role, method):
    if role is not None:
        flash_runtime.kv_transfer_config = KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role=role)
    if method is not None:
        flash_runtime.speculative_config = SimpleNamespace(custom_method=method)
    if role == "kv_both":
        error = "separate KV producer and consumer"
    elif role == "kv_producer" and method:
        error = "on a KV producer"
    elif method == "mtp":
        error = "requires DFly"
    else:
        model.validate_runtime(flash_runtime)
        return
    with pytest.raises(ValueError, match=error):
        model.validate_runtime(flash_runtime)


@pytest.mark.parametrize("unsupported", ["graph", "sequence_parallel", "no_ihc"])
def test_pipeline_rejects_unsupported_execution_modes(flash_runtime, unsupported):
    flash_runtime.model_config.enforce_eager = unsupported != "graph"
    flash_runtime.model_config.hf_text_config.enable_ihc = unsupported != "no_ihc"
    flash_runtime.parallel_config.use_sequence_parallel_moe = unsupported == "sequence_parallel"
    with pytest.raises(ValueError, match="eager iHC"):
        model.validate_runtime(flash_runtime)


@pytest.mark.parametrize(
    "pp,partition,index_layers,kv_layers,off_stage",
    [
        (1, None, DFLY_SOURCES, DFLY_SOURCES, None),
        (2, None, DFLY_SOURCES, DFLY_SOURCES, None),
        (2, "25,17", DFLY_SOURCES, DFLY_SOURCES, None),
        (2, "25,17", 29, [41, 25], None),
        (3, "12,13,17", DFLY_SOURCES, DFLY_SOURCES, None),
        (2, "26,16", 25, [29], 25),
        (2, "26,16", 29, [25], 25),
        (3, None, DFLY_SOURCES, DFLY_SOURCES, 25),
    ],
)
def test_dfly_requires_local_index_and_kv_sources(monkeypatch, pp, partition, index_layers, kv_layers, off_stage):
    monkeypatch.setattr(envs, "VLLM_PP_LAYER_PARTITION", partition)
    target = SimpleNamespace(
        model="flash",
        max_model_len=1024,
        quantization=None,
        hf_config=SimpleNamespace(
            dfly_num_hidden_layers=len(kv_layers),
            dfly_target_index_layer=index_layers,
            dfly_target_kv_layers=kv_layers,
            dfly_mask_token_id=0,
        ),
        hf_text_config=SimpleNamespace(
            model_type="hy_v4_flash",
            num_hidden_layers=42,
            layer_types=[flash_config.SPARSE_ATTENTION] * 42,
            rope_for_layer=lambda _: {},
            vocab_size=4,
            hidden_size=4,
            index_topk=2,
        ),
    )
    spec = SimpleNamespace(
        model=target.model,
        num_speculative_tokens=5,
        target_model_config=target,
        target_parallel_config=ParallelConfig(
            tensor_parallel_size=2, pipeline_parallel_size=pp, distributed_executor_backend="mp"
        ),
        quantization=None,
        max_model_len=None,
        draft_tensor_parallel_size=None,
        create_draft_parallel_config=SpeculativeConfig.create_draft_parallel_config,
    )
    if off_stage is not None:
        with pytest.raises(ValueError, match=rf"last PP stage.*Off-stage layers: \[{off_stage}\]"):
            flash_config.FlashDFlyConfig.configure(spec)
    else:
        expected_indices = [index_layers] * len(kv_layers) if isinstance(index_layers, int) else list(index_layers)
        expected_kv_layers = list(kv_layers)
        flash_config.FlashDFlyConfig.configure(spec)
        assert spec.draft_parallel_config.pipeline_parallel_size == 1
        assert spec.draft_parallel_config.tensor_parallel_size == 2
        draft_config = spec.draft_model_config.hf_text_config
        assert draft_config.target_index_layer == expected_indices
        assert draft_config.target_kv_layers == expected_kv_layers


@pytest.mark.parametrize(
    "rank,dfly,tied,owns_embedding",
    [
        (0, True, False, True),
        (1, True, False, False),
        (2, True, False, True),
        (2, False, False, False),
        (2, True, True, True),
    ],
)
def test_pipeline_loads_target_embedding_for_local_draft(monkeypatch, rank, dfly, tied, owns_embedding):
    # Real stages live in separate workers. The loader caches missing layers by model identity.
    monkeypatch.setattr(model_utils, "_model_to_pp_missing_layer_names", {})
    backbone_embedding = torch.nn.Embedding(4, 2) if rank == 0 or tied else model.PPMissingLayer()

    def init_backbone(self, *, vllm_config, prefix):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(engram_layer_ids=[], vocab_size=4, hidden_size=2)
        self.start_layer, self.end_layer = rank, rank + 1
        self.layers = torch.nn.ModuleList()
        self.embed_tokens = backbone_embedding

    monkeypatch.setattr(model.HYV4Model, "__init__", init_backbone)
    monkeypatch.setattr(model, "get_pp_group", lambda: SimpleNamespace(is_last_rank=rank == 2))
    monkeypatch.setattr(model, "VocabParallelEmbedding", torch.nn.Embedding)
    stage = model.AscendHYV4FlashModel(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=3, use_sequence_parallel_moe=False),
            speculative_config=SimpleNamespace(custom_method="dfly") if dfly else None,
        )
    )
    weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    loaded = stage.load_weights([("embed_tokens.weight", weight)])
    if owns_embedding:
        assert loaded == {"embed_tokens.weight"}
        torch.testing.assert_close(stage.embed_input_ids(torch.tensor([2, 0])), weight[[2, 0]])
    else:
        assert not loaded and isinstance(stage.embed_tokens, model.PPMissingLayer)
    if rank == 0 or tied:
        assert stage.embed_tokens is backbone_embedding


@pytest.mark.parametrize("tokens", [[], [7, 3, 7]])
def test_text_model_provides_mrope_positions_to_runner(tokens):
    text_model = model.AscendHYV4FlashForCausalLM.__new__(model.AscendHYV4FlashForCausalLM)
    torch.nn.Module.__init__(text_model)
    assert isinstance(text_model, SupportsMRoPE)
    with torch.device("meta"):
        positions, delta = text_model.get_mrope_input_positions(tokens, [])
    torch.testing.assert_close(positions, torch.arange(len(tokens), device="cpu").expand(3, -1))
    assert delta == 0


def test_nonfirst_stage_uses_global_engram_index_and_its_own_layers(monkeypatch):
    received = torch.tensor([[1.0, 2.0]])
    hashes = torch.tensor([[-1], [7]])
    captured = []

    def apply_engram(hidden, layer_hashes, embedding_rows):
        captured.append((layer_hashes, embedding_rows))
        return hidden + 3

    class StageLayer:
        hc_attn_layer = SimpleNamespace(prepare_input=lambda hidden: hidden)
        engram_layer = staticmethod(apply_engram)

        def __call__(self, positions, hidden, residual):
            return hidden * 2, None

    stage = SimpleNamespace(
        start_layer=1,
        end_layer=2,
        layers=[None, StageLayer(), None],
        engram_hash_indices={1: 1},
        pp_buffers={},
        finish_hidden_states=lambda hidden: hidden - 1,
    )
    monkeypatch.setattr(model, "get_pp_group", lambda: SimpleNamespace(is_first_rank=False, is_last_rank=True))
    monkeypatch.setattr(model, "copy_pp_buffers", lambda source, buffers: None)
    result = model.AscendHYV4FlashModel._forward_stage_with_engram(
        stage, None, None, {"hidden_states": received}, None, None, (hashes, {1: "stage rows"}), False
    )
    torch.testing.assert_close(result, (received + 3) * 2 - 1)
    assert len(captured) == 1 and captured[0][1] == "stage rows"
    torch.testing.assert_close(captured[0][0], hashes[1])
