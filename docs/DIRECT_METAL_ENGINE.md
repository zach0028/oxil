# Writing a Direct Metal 3/4 Decode Engine Behind libmlx for 1M-Context Qwen4 MoE

Repository: https://github.com/zach0028/oxil

OXIL is a Rust inference server for Apple Silicon built around the 40-layer Qwen4 35B-A3B MoE architecture (30 Gated DeltaNet layers, 10 Query-Sparse Attention layers, 256 experts top-8 + shared).
For v0.1.8, we kept prefill, vision, and 1M-token KV/SSD cache management on `libmlx`, and wrote a standalone Metal 3/4 decode engine (`crates/oxil-metal`) that operates zero-copy on the same `MTLBuffer` allocations.
This note documents the hybrid boundary, the 18-stage M1 Max profiling trace that cut an `L=8` speculative verify step from `51.79 ms` to `34.65 ms`, the numerical checks we ran across 2..8-bit affine and trellis weights, and the current limits.

## 1. Why a Hybrid Architecture Instead of Replacing MLX

Pure custom Metal engines beat `libmlx` on small-batch decode (`L = 1..16`) because they can fuse layer boundaries, keep intermediate activations in threadgroup memory or registers, and pack an entire 40-layer step into 1-2 command buffers with zero graph-building overhead.
On the other hand, chunked prefill up to 1,048,576 tokens, mid-context HYPIC cache stitching, vision encoding, and NVMe SSD checkpoint hydration already ran stably on `libmlx` with exact needle recall.

Rewriting prefill from scratch before shipping would have risked regressions at 500K-1M tokens for little immediate gain on M1-M4. Splitting the engine along the prefill/decode seam let us keep 1M-context stability intact while eliminating `libmlx` dispatch overhead from the decode loop:

```text
+-----------------------------------------------------------------------------+
|                         OXIL Server (Rust, v0.1.8)                          |
+--------------------------------------+--------------------------------------+
|       PREFILL / CACHE (libmlx)       |     DECODE / SPEC (oxil-metal)       |
|  - 2K..1M chunked prefill            |  - DFlash2 draft (1-CB Metal 3/4)    |
|  - HYPIC prefix & mid-edit stitch    |  - Qwen4 L=1..16 verify (2-CB)       |
|  - NVMe SSD KV checkpoints           |      CB0 kick: layers 0..3           |
|  - Vision encoder (lazy mmproj)      |      CB1 body: layers 4..39 + lm_head|
|  - TQ4 KV + GDN state ownership      |      ordered via MTLEvent            |
|                                      |  - Async commit step (MTLEvent)      |
+------------------+-------------------+------------------+-------------------+
                   |                                      |
                   |   Zero-copy MTLBuffer + byte offset  |
                   |   MLX eval/sync + CoW write guards   |
                   v                                      v
+-----------------------------------------------------------------------------+
|                  Unified Memory (Apple Silicon MTLBuffer)                   |
|   Weights: 2/3/4/5/6/8-bit affine + FITQ v1.0 / oQh v2 trellis + PLE mmap   |
|   Mutable state: TQ4 / BF16 KV pages, GDN conv/rec state, OxilArena scratch |
+-----------------------------------------------------------------------------+
```

### Making the MLX / Direct Metal Boundary Safe

Sharing live buffers between two Metal submitters (`libmlx` and our own `MTLCommandQueue` / Metal 4 queue) introduces two subtle failure modes:

1. **In-flight hazards**: before entering `oxil_metal_qwen4_verify_step`, Rust synchronizes any pending `libmlx` evaluation on the live KV/GDN buffers and attaches transient `MTLResidencySet` entries on Metal 4.
2. **Copy-on-write aliasing**: MLX arrays can share underlying storage until mutated. Every cache buffer mutated in-place by `oxil-metal` (KV append, GDN recurrent state, speculative commit) goes through a CoW uniqueness guard, and speculative `PendingTaps` use an explicit LIFO drop guard so cancelled requests never leave dangling Metal buffers.

Within decode itself, `crates/oxil-metal/cpp/oxil_qwen4.mm` splits each 40-layer verify forward into two command buffers (`kick_end = 4`): layers `0..3` are encoded and committed immediately (`kick = 3.67 ms`) so the GPU starts executing while the CPU encodes layers `4..39` and `lm_head` into `body` (`30.97 ms`), synchronized on the GPU via `MTLEvent`. All temporary activations live in a pre-allocated bump arena (`OxilArena`), so decode allocates zero `MTLBuffer`s per token.

## 2. What Per-Stage Profiling Taught Us on M1 Max (64 GB)

After rewriting the decode kernels, our first full-model run on `Swift-Qwen4-35B-A3B-MLX-4bit` (`kv=tq4`, `ple=mmap`, `L=8` DFlash2 verify) regressed to `51.79 ms` per step and `18.4 tok/s` at `22.3K` context. Guessing from microbenchmarks was misleading, so we added an 18-stage GPU timer (`[oxil-prof]`) directly inside `oxil_qwen4.mm`.

The trace isolated five distinct bottlenecks on Apple7 (M1 Max, 32 GPU cores, 400 GB/s):

```text
+-----------------------------------+------------------+------------------+------------------+
| Kernel / Stage (Swift-4bit, L=8)  | Before (2ae3e25) | After (729e4e5+) | Delta            |
+-----------------------------------+------------------+------------------+------------------+
| QSA TQ4 attention (qwen4_qsa_attn)| 5.87 / ~120 ms   | 0.92 / ~4 ms     | -95% at 22.3K    |
| QGEMM MMA projections (oxil_qgemm)| 13.09 ms (sk4)   | 7.61 ms (1-acc)  | -5.48 ms         |
| Fused Hyper-Connections (hc_fused)| 10.14 ms (2-acc) | 6.27 ms (1-acc)  | -3.87 ms         |
| MoE dense router (oxil_qgemm_skin)| 3.90 ms          | 2.22 ms          | -1.68 ms         |
| GDN recurrence (qwen4_gdn)        | 3.10 ms (eb9572) | 1.84 ms          | -41%             |
| Total L=8 UNSPLIT 2-CB GPU time   | 51.79 ms         | 34.65 ms         | -33%             |
+-----------------------------------+------------------+------------------+------------------+
```

Here is the full 18-stage breakdown on M1 Max at `L=8` (`SPLIT(m=2)` sums to `37.79-38.19 ms` because inserting timing splits adds ~3 ms of inter-CB overhead; unsplit 2-CB runs in `34.65 ms`):

```text
Stage          ms   Share   Notes
embed        0.02    0.1%   token lookup
ple          0.15    0.4%   per-layer embedding (pread mmap or RAM)
hc_attn      3.11    8.1%   register-resident H=2048 inject_norm + HC mix
gdn_in       4.07   10.7%   30x GDN fused input projection (QGEMM MMA)
gdn_rec      1.84    4.8%   30x GDN zero-barrier d=128 4-row recurrence
gdn_out      1.78    4.7%   30x GDN output projection
qsa_qkv      1.19    3.1%   10x QSA QKV + indexer projection
qsa_attn     1.11    2.9%   10x QSA TQ4 4-blk cooperative staging + bitonic Top-K
qsa_out      0.58    1.5%   10x QSA fused sigmoid output gate + out_proj
hc_mlp       3.09    8.1%   fused Split-K=8 HC up_mix (removes reduce_silu_mma)
moe_route    2.22    5.8%   wave-balanced N=256/257 router + register route_pack
moe_gu_s     3.83   10.1%   MoE gate_up (small active-token buckets)
moe_gu_b     5.33   14.0%   MoE gate_up (large active-token buckets)
moe_dn_s     2.95    7.8%   MoE down_proj (small buckets)
moe_dn_b     3.29    8.6%   MoE down_proj (large buckets)
moe_comb     0.38    1.0%   top-8 weighted combine + shared expert
final_hc     0.07    0.2%   final residual collapse + RMSNorm
lm_head      2.13    5.6%   full 248,320-vocab logits (1.36 ms fused Q4 greedy argmax)
```

Three non-obvious lessons came directly out of that trace:

- **Register pressure beats theoretical reuse on Apple7.** Using two `simdgroup_matrix` accumulators in Hyper-Connections and over-splitting `QGEMM` (`sk4_`) spilled registers and stalled occupancy. Reverting to 1-accumulator MMA and removing threadgroup barriers inside `qwen4_gdn.hpp` recovered `>11 ms` per step.
- **TQ4 attention stalls on scalar LUT loads at 22K+.** Moving TQ4 dequantization to 4-block cooperative threadgroup staging, `simd_shuffle` centroid LUT lookups, 16-block SRAM-cached QSA scoring, and a 512-element register-shuffle bitonic Top-K with deterministic 32-bit tie-breaking cut `22.3K` attention cost by `95%`.
- **Fused greedy `lm_head` argmax avoids materializing 248K x 8 logits.** On M1 Max, `qgemm_m3_argmax.hpp` completes `Q4 L=8` in `1.36 ms` (`128.6 GB/s`), `Q4 L=1` in `576.6 us` (`304.1 GB/s`), and `Q3 L=1` in `612.5 us` (`222.8 GB/s`).

## 3. Weight Formats, Hardware Tiers, and Lossless Verification

Early v0.1.8 prototypes only accelerated 4-bit affine MLX packs and fell back to `libmlx` on 3-bit/6-bit mixed packs (`oQ4e-mtp`, `oQ6e`) and trellis checkpoints (`FITQ v1.0`, `oQh v2`). In `8fc4596`, Direct Metal covers all formats natively:

- **Affine 2 / 3 / 4 / 5 / 6 / 8-bit**: `qwen4_quant_dot32.hpp` provides zero-stack-array pre-scaled 16- and 32-element coalesced dot helpers across every bit-width, including mixed `(routed, shared)` MoE layers (`Q3+Q8`, `Q6+Q8`). Vectorized SRAM unpack uses `0x64006400u` `half2` bias-free integer-to-float conversion on Apple7/8 (avoiding FP16 subnormal loss) and `0x43004300u` `bfloat2` on Apple9+.
- **FITQ v1.0 & oQh v2 trellis (`t2..t6` + `plain8`)**: `oxil_qwen4_fitq.mm` dispatches `l_tile = min(m, 4)` across all trellis codes `t2..t6`, halving weight DRAM reads at `L=8` for `oQ4h` and `FITQ-4.00bpw` while remaining 0-ULP bit-exact against our CPU/MLX reference (`oQh` oracle `KL = 3.96e-6`, `62/62` top-1 match).
- **Multi-generation GPU tiers (`oxil_context.mm`)**:
  - `apple7-8-metal3.1` (M1/M2): MSL 3.1 FP16 `simdgroup_matrix` + FP32 accumulation.
  - `apple9-metal3.2-bfloat` (M3/M4): native MSL 3.2 `bfloat` path, verified with live cross-target MSL 3.2 compilation tests across `2/3/4/5/6/8`-bit and FITQ codes `3..6`.
  - `apple10-metal4-nax` (M5+): Metal 4 command queue, residency sets, and probe-compiled `mpp::tensor_ops::matmul2d` NAX kernels (`qgemm_m4_nax.hpp`) with clean fallback to Metal 3 if unavailable.
  - Binary pipeline caches (`~/Library/Caches/oxil/oxil_metal_v018r7_*.metallib`, 21 MB) are auto-pruned on boot so stale versions never accumulate on disk.
- **Lossless speculative decoding (`DFlash2` + `MTP` + `SAM`)**:
  - Both `DFlash2` (`L=8`) and `SuffixLookup` (`SAM`, 131,072-token window, `L=8` on `8..11`-token matches, `L=16` on `>=12`-token verbatim matches) use exact Leviathan verification in greedy and stochastic (`temp > 0`) modes.
  - Greedy requests with `presence_penalty != 0` stay fully speculative via exact point-mass penalized argmax in `SparseDist` (instead of dropping to `L=1`).
  - `AdaptivePolicy` isolates `SAM` misses from `DFlash2`'s EMA window, keeps `DFlash2` active inside long `<tool_call>` code payloads, and backs off (`12 -> 24 -> 48`) on high-entropy fenced blocks.

All GPU kernels are validated against FP64 CPU references across `{2, 3, 4, 6, 8}` bits (`oxil_v018_verify.mm`) plus a 40-layer KL divergence oracle (`5/5` top-5 overlap at `256` and `22.3K` TQ4 on `Swift-4bit` and `oQ4e-mtp`).

## 4. Measured Numbers (M1 Max 64 GB, Swift-Qwen4-35B-A3B-MLX-4bit)

All figures below were measured on an M1 Max 64 GB (`400 GB/s`, `kv=tq4`, `DFlash2`, `PLE mmap` unless noted). We separate raw engine peak from full HTTP server benchmarks so there is no ambiguity:

```text
+--------------------------------------------------+---------------------+------------------------+
| Benchmark (M1 Max 64 GB, Swift-4bit, TQ4)        | Measured            | Reference / Notes      |
+--------------------------------------------------+---------------------+------------------------+
| Cold Short Request TTFT (oxil bench)             | 124.0 ms            | vs 911.4 ms in v0.1.6  |
| Coding Greedy 450 tok (oxil bench, server)       | 92.2 tok/s          | vs 76.6 tok/s (+20%)   |
| Coding Sampled temp=0.6 300 tok (server)         | 94.1 - 97.2 tok/s   | vs 74.1 tok/s (+27-31%)|
| Engine peak decode (oxil-bench, high-AL text)    | 162.1 tok/s         | 129/129 exact (oQ4e:147)|
| Warm decode 22.3K / 64K (server, hot_live)       | 46.4-61.1 / 48.6 t/s| 2/2 needles, +0.56MB sw|
| Live 1M context (1,012,496 tok, warm hot_live)   | 278 ms warm TTFT    | 2/2 needles, 41.4 GiB  |
| Cold NVMe SSD resume (500K / 986K, 0 GB warm RAM)| 3.3 s / 24.1 s      | KL 0.005 at 500K       |
+--------------------------------------------------+---------------------+------------------------+
```

## 5. Honest Current Limits

- **Single-sequence serving (`c = 1`)**: requests are currently queued sequentially. Continuous batching (`B > 1`) for multi-agent swarms is not implemented yet and is next on the roadmap.
- **Qwen4-specialized decode**: `oxil-metal` targets the Qwen4 hybrid GDN + QSA MoE architecture (affine and FITQ/oQh trellis). It is not a general-purpose runtime for arbitrary HuggingFace architectures.
- **Prefill remains on `libmlx`**: on base M5 (10 GPU cores), `libmlx` prefill trails dedicated Metal 4 NAX prefill kernels. We deliberately kept prefill on `libmlx` in v0.1.8 to avoid risking 1M-context stability without physical M5 hardware to verify live prefill numerics.
- **`L=16` is suffix-only for now**: target verification handles `L <= 16`, but `DFlash2` still drafts `L = 8` blocks; `L = 16` only activates when `SAM` finds a `>= 12`-token verbatim match in the 128K window.
- **M3/M4/M5 hardware testing**: Apple9 (`bfloat`) and Apple10 (`Metal 4 NAX`) kernels pass cross-target compilation and parity tests, but all full-model timings in this post were measured on our local M1 Max (`Apple7`).

## 6. Try It

```bash
brew install zach0028/oxil/oxil
oxil models pull swift-qwen4
oxil start
```

`oxil models pull swift-qwen4` automatically bundles the companion `DFlash2` draft checkpoint (~790 MB). On 24 GB Macs, use `oxil models pull qwen4-oq2.5e` (or opt-in trellis `qwen4-oq2.5h` / `qwen4-oq3h`). Run `oxil bench --markdown` after startup to check your local numbers and hardware preflight.
