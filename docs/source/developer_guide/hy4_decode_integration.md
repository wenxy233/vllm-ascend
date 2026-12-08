# HY4 Flash on Ascend

HY4 Flash supports text and vision-language serving with Model Runner V2,
BF16 execution, FP8 weights and FP8 KV on Ascend 950DT. DFly, prefix caching
and Mooncake PD separation are supported. Eager pipeline parallelism is
available for dedicated Prefill, standalone serving and Mooncake pull Decode.

## Dependencies and launch

Use vLLM `ba15685ab7f4f5fbed8630bbb7441f8837e76fbe` with the bundled
`patches/hy4flash-vllm-ba15685.patch`. The patch supplies matching model,
runner, scheduler and PD interfaces. Source archives need
`SETUPTOOLS_SCM_PRETEND_VERSION=0.33.0.dev0+gba15685` during installation
so development-version feature selection stays correct.

The recorded environment uses Python 3.12, CANN/HIXL 9.3, torch-npu
2.10.0.post7, triton-ascend 3.6.0.post2 and CANN transformer custom operators.
These native dependencies are external. Register torch-npu before probing
Triton or loading RoPE kernels.

Use `examples/hy4flash/start_hy4flash.sh` for one service, or the
[PD launch examples](../../../examples/hy4flash/pd_118/README.md) for separate
Prefill and Decode services. Update model, source and CANN paths for your host.
Mooncake's `kv_connector_extra_config.ascend_local_comm_res_path` must point
to that host's per-device transport descriptors. Start the PD proxy separately.

For native CPU Engram lookup, compile `engram_row_lookup_cpu.cpp` with
`g++ -O3 -std=c++17 -shared -fPIC -fvisibility=hidden` and install the resulting
`engram_row_lookup_cpu.so` beside its source before starting workers.
An absent library retains host gather. CPU offload and DP shared tables
remain controlled by `--engram-config`.

## Pipeline parallelism with DFly

Run this Bash setup in each service terminal in the prepared 950DT environment.
Set `MODEL` to the same checkpoint for every service.

```bash
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
MODEL=tencent/Hy4-flash-FP8
common=(--served-model-name hy4-flash --trust-remote-code --distributed-executor-backend mp
        --dtype bfloat16 --enforce-eager --enable-expert-parallel --enable-chunked-prefill --enable-prefix-caching
        --kv-cache-dtype fp8 --block-size 64 --max-model-len 2048
        --max-num-seqs 2 --max-num-batched-tokens 256
        --engram-config '{"cpu_offload":true}'
        --additional-config '{"enable_fused_mc2":0,"enable_mlapo":false,"enable_flashcomm1":false}')
dfly=(--speculative-config '{"method":"dfly","num_speculative_tokens":5}')
```

### Standalone serving on four devices

Each target stage uses TP2. The last stage loads the target input embedding
and runs DFly with the same TP group. Omit `"${dfly[@]}"` for target-only PP2.

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 vllm serve "$MODEL" "${common[@]}" \
  --tensor-parallel-size 2 --pipeline-parallel-size 2 "${dfly[@]}"
```

DFly reads target index snapshots and packed KV on the last stage. For the
42-layer checkpoint, these are zero-based layers 25, 29, 33, 37 and 41.
The default PP2 partition places all five in `[21, 42)`. A custom
`VLLM_PP_LAYER_PARTITION=25,17` also works. A partition such as `26,16`
fails configuration because layer 25 belongs to the first stage. Only target
decoder layers count toward the partition. PP requires eager iHC, PCP1, DCP1
and sequence-parallel MoE disabled.

### Mooncake pull with Decode PP

On one eight-device host, start one TP4/PP1 Prefill service and one TP2/PP2
Decode service. Both use DP1, PCP1 and DCP1. Replace each HIXL directory with
the path containing the transport descriptors for that endpoint's devices.

In the Prefill terminal, start the KV producer on devices 0–3.

```bash
p_kv='{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","engine_id":"hy4-p","kv_port":30000,
       "kv_connector_extra_config":{"use_layerwise":false,"ascend_local_comm_res_path":"/path/to/p-resources",
       "prefill":{"tp_size":4,"pp_size":1,"dp_size":1},"decode":{"tp_size":2,"pp_size":2,"dp_size":1}}}'
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 HCCL_IF_BASE_PORT=47500 vllm serve "$MODEL" "${common[@]}" \
  --tensor-parallel-size 4 --pipeline-parallel-size 1 --port 8100 --kv-transfer-config "$p_kv"
```

In the Decode terminal, start the KV consumer on devices 4–7. Each stage
pulls whole pages for its local layers. The last stage runs DFly.

```bash
d_kv='{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","engine_id":"hy4-d","kv_port":30100,
       "kv_connector_extra_config":{"use_layerwise":false,"ascend_local_comm_res_path":"/path/to/d-resources",
       "prefill":{"tp_size":4,"pp_size":1,"dp_size":1},"decode":{"tp_size":2,"pp_size":2,"dp_size":1}}}'
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 HCCL_IF_BASE_PORT=47600 vllm serve "$MODEL" "${common[@]}" \
  --tensor-parallel-size 2 --pipeline-parallel-size 2 --port 8200 --kv-transfer-config "$d_kv" "${dfly[@]}"
```

Route the PD proxy to Prefill port 8100 and Decode port 8200 on this host.

## Optimization controls

| Additional-config key | Default | Supported path |
| --- | --- | --- |
| `hy4flash_dfly_dp_graph` | `false` | Local TP1/DP Draft graph with DFly and `FULL_DECODE_ONLY`; input preparation stays outside the graph. |
| `hy4flash_cann_indexer_decode` | `false` | Paged IndexPool selection for supported Decode batches. |
| `hy4flash_cann_c8_decode` | `false` | Compact C8 sparse Decode attention. |
| `hy4flash_cann_c8_swa_decode` | `false` | Compact C8 sliding-window Decode attention. |

See the [C8 Decode guide](hy4_decode_c8.md) for shape guards and cache lifetime.
Unsupported shapes and layouts retain their fallbacks. Explicit eager mode
wins over Draft graph capture. Other former HY4 per-operator booleans and
experiment environment aliases are removed; use the supported keys above
with generic vLLM/Ascend settings.

## Code layout

| Module | Responsibility |
| --- | --- |
| `attention.py` | Backend metadata, projections, cache writes and shared output arithmetic. |
| `attention_eager.py` | Eager Prefill and Decode, including mixed batches. |
| `attention_decode.py` | Paged Decode selection, graph execution and incremental IndexPool. |
| `attention_ops.py` | Shared geometry, projections, output gates and FP32 Decode attention. |
| `cache.py`, `c8_attention.py` | Packed C8 cache reads/writes, stable compaction and CANN attention adapters. |
| `cache_config.py` | Lightweight cache layout and transfer descriptors used by the common planner and Mooncake. |
| `indexer.py` | IndexPool cache, FP8 encoding, selection and paged Decode updates. |
| `engram.py`, `engram_hash.py`, `engram_ops.py` | Engram layers, hashes, CPU staging and row kernels. |
| `dfly.py`, `dfly_speculator.py`, `dfly_ops.py` | Draft model, speculative execution and input preparation kernels. |
| `ihc.py` | HyperConnection layers and fused first-layer preparation. |
| `model_state.py`, `config.py` | Runner state, graph dispatch, embedding preparation and DFly configuration. |
| `ops.py`, `prefill_ops/` | Decode and Prefill operator interfaces; Prefill kernels are grouped into cache, Indexer and fusion modules. |

The FP32 fallback retains KV and learned-sink normalization through softmax/PV
before the final cast. Stable compaction keeps valid rows and scores aligned.
CANN C8 scaling and rounded MoE/iHC boundaries are preserved. Experimental
prolog, FIA post-correction and alternate GPU scaling implementations have
been deleted.

## Validation

Run `tests/ut/models/test_hy_v4_flash*.py` with the paired runtime. Kernel
preparation tests use `TRITON_INTERPRET=1`. Run the hardware regression
`tests/e2e/nightly/single_node/ops/singlecard_ops/test_hy4_decode_c8.py` on an
available NPU. Component checks do not establish full-model accuracy or speed.

On four 950DTs, run
`tests/e2e/pull_request/four_card/model_runner_v2/test_spec_pp_accuracy.py::test_hy4_flash_dfly_pp_matches_target_tokens`.
It compares greedy output IDs against target-only PP2 and checks that DFly
proposed and accepted tokens. For PD, send a fresh short prompt and a fresh
prompt longer than the 512-token sliding window through the proxy. With
Decode otherwise idle, read `vllm:external_prefix_cache_hits_total` on its
`/metrics` endpoint before and after each request. Wait for the next stats
update and verify a positive delta in hit tokens for each prompt. Compare
the greedy output IDs with standalone target-only PP2 for the same inputs.

Use AISBench for real-model validation and retain its original result files.
Use the official chat prompt/template for AIME and GPQA. For pure Prefill,
set output length to one and retain raw TTFT. For pure Decode, warm the prefix
through P, retain the P-to-D route, then measure steady-state ITL at the
requested concurrency. Pin P and D to the same revision and record graph
replay and enabled optimization keys.
