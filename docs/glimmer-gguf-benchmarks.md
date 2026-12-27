# Muse Glimmer 1.5 30B on M5 Pro

On this Mac, **Splash processed a cold ~15K prompt in 16.8 s versus 126.6 s for Oxil GGUF**. Both loaded the same Unsloth target file. They did **not** use the same drafter, precision policy or verification algorithm. These are measurements of three serving configurations, not an isolated comparison of GGUF versus MLX or proof of equivalent quality.

## Single-request results

Apple M5 Pro (20 GPU cores), 64 GB unified memory, macOS 26.7.3. One sequential run per configuration, text only, after server startup. Lower is better for time to first token (TTFT); higher is better for throughput.

| Metric | Oxil GGUF + DFlash2 | Oxil MLX 4-bit + DFlash2 | Splash 1.9.2 GGUF + assistant |
|---|---:|---:|---:|
| Greedy Python coding, 450 tokens (tok/s) | 15.9 | 37.7 | 107.3 |
| Sampled Rust coding, 300 tokens (tok/s) | 28.7 | 35.2 | 80.1 |
| Cold prefill (prompt tok/s) | 116 | 137 | 871 |
| Cold prompt length (tokens) | 14,654 | 15,234 | 14,665 |
| Cold prefill TTFT (s) | 126.6 | 111.5 | 16.8 |
| Cached follow-up TTFT (ms) | 341.7 | 170.9 | 150.3 |
| Cached follow-up decode (tok/s) | 9.4 | 26.6 | 42.7 |
| Mid-edit TTFT (s) | 67.7 | 59.8 | 9.1 |

The cached answers were only 7, 16 and 8 tokens respectively. A single speculative cycle can move those rates substantially. Use the longer coding runs to compare sustained generation. The MLX column is the earlier release-build baseline on this branch, before the GGUF optimizations; it is not a fresh run of upstream `main`.

| Configuration | Target | Drafter | KV cache |
|---|---|---|---|
| Oxil GGUF | Unsloth `Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf` | Unsloth `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | `q4_asym` |
| Oxil MLX | `Duckets/Muse-Glimmer-1.5-30B-MLX-4bit` | `kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit` | `q4_asym` |
| Splash | Same Unsloth GGUF target | `meta-models/Muse-Glimmer-1.5-30B-assistant` (Safetensors) | `int8` |

## What Splash did on this machine

These observations come from **Splash 1.9.2 `serve --help`**, its startup calibration and per-request telemetry. The target and assistant were checked against the engine's open files. They describe public behavior, not a source-level analysis.

### Prefill: divide work and change precision

Splash kept the checkpoint weights in their stored formats. With `--activations auto`, it reported INT8 activations for eligible prefill chunks larger than 64 rows. This is distinct from the quantization of the weights on disk and from the INT8 KV cache. Smaller operands can reduce data movement and let supported hardware process more values per instruction. This run did not measure the resulting change in logits.

For long prompts, Splash calibrated how much feed-forward network (FFN) work to send to the Apple Neural Engine (ANE) while the GPU handled the rest. The reported split depended on chunk size:

| Calibration observation | Result |
|---|---|
| Calibration time, excluded from request timings | 24.7 s |
| From 550 rows | 33% ANE share |
| From 1,024 rows | 41% share in two steps |
| 1,024-row FFN layer | 16.3 ms split vs 20.6 ms GPU-only |
| 2,048-row FFN layer, **fitted estimate** | 38.4 ms split vs 52.2 ms GPU-only |

The 1,024-row result is about **21% less time for that layer**, not a 7.5× end-to-end speedup. It cannot explain the whole prefill gap. The calibration also suggests why the split is size-dependent: for small batches, moving and coordinating work can cost more than it saves. No GPU-only end-to-end control was run.

### Decode: choose how much work to verify

Splash measured decode step costs at startup for one to four concurrent lanes. With `--verify-rows auto`, its CLI describes choosing the step with the highest expected accepted tokens per unit cost, accounting for history length and acceptance learned from earlier cycles. More candidates are useful only if enough survive verification to justify the extra work.

For the Python prompt Splash reported **8.3 output tokens/cycle** at 107.3 tok/s; for Rust, **6.2** at 80.1 tok/s. Both imply about **77 ms per cycle**. Oxil GGUF reported 4.99 tokens/step over 90 greedy steps and 7.29 over 41 sampled steps. Using the measured rates, that's roughly **314 ms** and **254 ms** per step. These counters need not have identical boundaries, but the sampled result is instructive: Oxil emitted more tokens per step and still ran slower. Profile the cost of verification as well as acceptance.

Oxil caps the default GGUF greedy chain at seven rows to avoid switching from FP32 GEMV to half-precision MMA at eight. It uses the single-token attention path for linear greedy verification and advances the draft context with accepted target states. The sampled run used a 16-row block. Splash warns that automatic row selection can change even greedy or seeded outputs across runs. **Tokens per cycle are not an acceptance percentage or a quality measure.**

### Cache: distinguish a hit from a fast recomputation

Splash reused 14,688 of 14,727 prompt tokens from memory on the follow-up. In contrast, its mid-edit request reported **zero cached tokens** out of 7,883 and returned the correct `/* revB_patch */` comment. The 9.1 s edit result therefore reflects fast recomputation, not evidence of non-prefix cache stitching.

## Reproduction and controls

Run one server at a time. Use the [README setup](../README.md#muse-glimmer-15-gguf-experimental-text-only) for the local GGUF files. For each Oxil pair, start the release server with `--model-dir "$TARGET" --dflash-dir "$DRAFT" --kv-quant tq4 --max-batch-size 1 --port 8080`. Leave the experimental NAX prefill switch unset.

```sh
./target/release/oxil --host 127.0.0.1 --port 8080 bench --eval
./target/release/oxil --host 127.0.0.1 --port 8080 bench --long --context 32k
```

Stop Oxil before launching Splash. The offline command requires the Meta assistant to be cached locally:

```sh
splash serve --model unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ4_XS \
  --model-dir "$HOME/models/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf" \
  --language-only --offline --host 127.0.0.1 --port 8080 \
  --default-reasoning-effort off
```

Splash was measured with a streaming OpenAI client, **not** `oxil bench`. Replay the prompts in [`bench.rs`](../crates/oxil-cli/src/bench.rs) against `/v1/chat/completions` with `stream_options.include_usage=true`, `reasoning_effort=none`, and a fresh run tag. In order: cold OK, Python LRU (temperature 0), Rust ring buffer (0.6, seed 42), 290 `metric` functions, follow-up including the assistant's answer, then the 50/50/50 `alpha`/`beta`/`gamma` warm and edit requests. Chat templates and run tags differ. Splash reported zero reasoning tokens.

Time to first nonempty content is measured from request submission. Divide prompt tokens by TTFT for prefill; divide completion tokens minus one by elapsed time after first content for Splash decode. Oxil uses its server decode metric when available. These are application-level figures including scheduling, not isolated kernel timings.

**Next experiments, not results:** repeat cold runs with fresh cache salts, record medians and tail latencies, then change one Splash option at a time: `--disable-ane`, `--activations bf16`, `--kv-format q4_gs32_zpf16`, `--verify-rows all`. Hold the target, drafter and prompts fixed within each comparison. Collect token agreement and quality alongside speed. In Oxil, separate draft, verification and KV-commit time by row count before increasing the seven-row cap.

## Oxil validation and limits

- Before the GGUF changes to decode and draft context handling, the branch measured 13.9 tok/s greedy without drafting and 6.1 with drafting. The final full runs measured 15.5 and 15.9 respectively. These are separate tagged runs, not paired trials with identical tokens.
- The default build matched 36/36 greedy predictions with measured KL 0 against unoptimized GGUF (nine prompt lengths, four positions each, one repeated-text fixture). The five short greedy cases matched with and without drafting, including a cached prefix and a one-token limit. This does not establish parity for every context or sampling mode.
- Experimental FP16 NAX prefill reached peak KL **0.00311** against a **0.001** limit. It is disabled by default and excluded from the table.
- Both Oxil configurations passed code, decimal math, tool JSON and mini-retrieval checks. The GGUF draft run requested 32K context, received **28,101** actual prompt tokens and found both needles, with no net swap growth. Splash was not run through these quality gates.
- `make check` stopped at Metal 4 vs Metal 3 offset-8 parity (`rel_l2=0.002677`). The grouped GGML MoE NAX test also failed (`cosine=0`); the fork's first failing pair was Q5_K/IQ4_XS at T=16. Both failure classes reproduced on unmodified `b4980a9`, which does not cover the new Q5_K pair. The fork passed all six GGML parity tests with `OXIL_NO_METAL4_NAX=1`. This is diagnostic, not a passing default gate.
