# Qwen3.8-Flash-Next on Strix Halo: what we tried, what won, what we learned

This branch (`strix-halo-qwen-next`) is the exact llama.cpp build we run daily for **Qwen3.8-Flash-Next**
(arch `qwen4exp`, ~125B-param hybrid MoE) on an **AMD Strix Halo** laptop (ASUS ROG Flow Z13 GZ302,
Ryzen AI Max+ 395, Radeon 8060S `gfx1151`, 128 GB unified LPDDR5X), Vulkan/RADV backend.

Three months of benchmarking, from August to November 2026, took it from **12 t/s with stalls** to:

| | decode, short ctx (rewrite / novel code) | decode at 60k ctx | prefill 3.4k prompt | prefill at 60k |
|---|---|---|---|---|
| **this branch** | **64.0 / 46.2 t/s** | **57.3 / 38.4 t/s** | **1032 t/s** | **1078 t/s** |

Greedy, thinking off, 384-token generations, medians of 2 runs, 70 W "performance" profile on the real charger.
"rewrite" = rename-and-retype an existing class (draft-friendly), "novel" = write new code from a spec.
Production runs temp 1.0 with thinking on, which is about 15–20% slower than these greedy numbers.

- [Quick start](#quick-start)
- [What this branch is](#what-this-branch-is)
- [The winning configuration and why each flag is there](#the-winning-configuration)
- [Timeline: everything we tried](#timeline-everything-we-tried)
- [Rejected: things that did not work](#rejected)
- [Key learnings](#key-learnings)
- [How to benchmark without fooling yourself](#benchmarking-method)
- [Leads not yet tried](#leads-not-yet-tried)
- [Files in this folder](#files)

---

## Quick start

```bash
git clone -b strix-halo-qwen-next https://github.com/ThiagoLira/llama.cpp strix-llama
cd strix-llama
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build build -j16 --target llama-server
```

Weights (from Hugging Face, `unsloth/Qwen3.8-Flash-Next-GGUF`):
- **Target:** `UD-Q4_K_XL`, 4 shards, about 104 GB. We used revision `084c631ac2`. Do **not** take the
  November "Dynamic v3.1" IQ quants; see [quant types](#quant-types-matter-more-than-bits).
- **Draft:** the self-contained `Q4_K_M` MTP head from the repo's `MTP/` folder. Do not take the `shared-` variant.

Then:

```bash
MODEL=/path/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
DRAFT=/path/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf \
./strix-halo/start-llama.sh        # OpenAI-compatible server on 127.0.0.1:8080
```

The 4th shard holds the per-layer n-gram ("engram") embedding table. It is about 29 GB and stays memory-mapped
and lazy (`--lazy-mode on`), so it is not resident. Steady-state RSS is about 77 GB.

Kernel side: the GPU must be able to map about 100 GB of GTT. If loading fails with out-of-memory, raise `ttm.pages_limit`
(and on older kernels `amdgpu.gttsize`).

---

## What this branch is

```
ggml-org/llama.cpp
  └─ halo-box/strix-llama.cpp   master @ 1da4f8e50 (2026-11-26)   ← community Strix Halo fork
       ├─ merge halo-box/strix-llama.cpp PR #255  (open)  MTP prompt-processing speedup
       ├─ merge halo-box/strix-llama.cpp PR #310  (open)  one mat-vec pass for 9–16 columns on gfx1151
       └─ + this strix-halo/ folder (docs + bench kit only, no code changes)
```

- **[halo-box/strix-llama.cpp](https://github.com/halo-box/strix-llama.cpp)** is a community fork of llama.cpp aimed
  at gfx1151. It merges upstream every few days and adds a lot of `qwen4exp`-specific Vulkan work:
  - fused MoE `gate+up+SwiGLU` MUL_MAT_ID for q4_K/q5_K
  - q5_1 weight-streaming down-projection
  - QSA (sparse attention) block selection and scorer fused into a GEMM epilogue
  - mat-vec column chunking sized for speculative-verify batch widths
  - GDN prefill fold and hyper-connection chain fold
  - spec-rollback fixes
- **[PR #255](https://github.com/halo-box/strix-llama.cpp/pull/255)**: during prompt processing, the MTP draft keeps
  only the carry row of each prompt batch, and `eh_proj` becomes one GEMM over all streams and tokens. Worth
  **+13–18% prefill** when a drafter is loaded.
- **[PR #310](https://github.com/halo-box/strix-llama.cpp/pull/310)**: one mat-vec pass for 9–16 columns on gfx1151.
  Decode is neutral at n_max 7. Prefill gained slightly in combination with #255.

When those two PRs merge, plain `halo-box/strix-llama.cpp` master is equivalent.

---

## The winning configuration

```
LLAMA_ATTN_ROT_DISABLE=1 llama-server \
  -m Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  -md mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf -ngld 999 \
  --spec-type draft-mtp --spec-draft-n-max 7 --spec-draft-p-min 0.7 \
  --host 127.0.0.1 --port 8080 -np 1 -c 65536 -ngl 99 -fa on \
  --lazy-mode on -ub 2048 -b 2048 \
  --reasoning-effort medium --reasoning-budget 1536 \
  --reasoning-budget-message "Alright, I have thought about this long enough. Let me stop deliberating and write the final answer now." \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

| flag | why |
|---|---|
| `UD-Q4_K_XL` target | Experts are Q4_K (gate/up) and Q5_1 (down). Those are exactly the types the fork's fused MoE kernels handle. On this fork it beats UD-IQ4_XS by +2% decode at 60k and **+22–29% prefill**, despite being 10 GB larger. Against the best upstream build it was +9% decode at 60k and +66–144% prefill. |
| `-md <Q4_K_M MTP head>` `--spec-type draft-mtp` | Multi-token-prediction speculative decoding. Acceptance is 0.95–0.99 on rewrites and 0.80–0.85 on novel code. Roughly doubles decode over no drafter. |
| `--spec-draft-n-max 7` | 7 drafted + 1 = **verify batch of 8**, which is where the Vulkan mat-vec path tops out. n_max 8 makes a batch of 9 and falls off that path. Before the fork's chunking it collapsed to 29.7 t/s; with it, 8/10/12 are still 10–15% slower. |
| `--spec-draft-p-min 0.7` | Below 0.7, novel-code throughput drops (0.0: rewrite +3% but novel −6%; 0.3/0.5: worse on both). |
| `-ub 2048 -b 2048` | +8–10% prefill over 1024 on long prompts. Only prefill moves; decode is unaffected. |
| `-fa on`, f16 KV | Quantized KV (`-ctk q8_0 -ctv q8_0`) costs **20–35% prefill** on this fork, and memory is not the bottleneck at 128 GB. |
| `--lazy-mode on` | Keeps the 29 GB engram/PLE table on disk-backed mmap and reads rows on demand. |
| `-np 1` | One slot. Upstream's new default is 4 slots (and port 9931), which costs about 7% decode. Pass both explicitly. |
| `LLAMA_ATTN_ROT_DISABLE=1` | Correctness flag required by the model card for this arch. |
| `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0` | Qwen's thinking-mode preset. A lower temperature (0.7/0.8, the instruct preset) is a known trigger for runaway thinking loops. **Keep top-k on.** A client sending `top_k: 0` with `min_p 0` makes top-p sort the whole 150k vocab on the CPU for every token, which costs −18%. |
| `--reasoning-effort medium` + `--reasoning-budget 1536` + soft message | Medium, not low, for agent loops: low caused failed tool calls and retries. The budget message makes the model wrap up gracefully instead of being cut off with a hard `</think>`. |

---

## Timeline: everything we tried

All numbers are decode t/s (rewrite / novel) unless marked. Absolute numbers shift between days (see
[benchmarking](#benchmarking-method)), so trust the deltas inside one run more than comparisons across runs.

### 2026-08-28: from 12 t/s and stalls to a stable 24

- **Started at 12.35 t/s**, with upstream llama.cpp, IQ4_XS, and no drafter.
- **Small-m split-k for tall-skinny matmuls** (our patch, later upstreamed): the hyper-connection inject matmuls
  (m=4, k=10240) got **6.9× faster**.
- **hc-inject decomposition** (our patch): for single-token decode, the f32 m=4 inject mat-vec was rewritten as a
  broadcast MUL plus SUM_ROWS. That removed about 18k tiny 4-workgroup dispatches per request, and **base decode
  went from 23.4 to about 34 t/s**. The direct cost was only 3% of GPU time, but the tiny dispatches were blocking
  kernel overlap everywhere.
- **Root-caused the MTP "stall" bug.** On hybrid (recurrent + attention) models, every rejected draft round restored
  the *entire* recurrent state: delta-net states plus PLE history, hundreds of MB. At low acceptance that became a
  restore storm, and decode fell about 25× (to 0.4–2 t/s). A windowed acceptance gate stopped it, but drafting was
  net-negative until rollback got cheap.

### 2026-08-29: MTP made viable

- Ported three commits from the Nathanw1014 `strix-halo-vulkan` fork:
  - on-device speculative checkpoints
  - no re-verify of replayed tokens (that was the livelock)
  - exact recurrent rollback
- The draft-head quant should **match the target** (Q4_K_M head > Q8_0 head). Correlated quantization error raises
  acceptance.
- **ROCm/HIP comparison** (drluoto's branch, with ngram-mod stacking). HIP wins *only* verbatim-copy rewrites at
  short context (49 t/s with 50-token ngram runs). Our Vulkan MTP won novel code by +70% and deep-context rewrite by
  +30%, because acceptance was 0.90–0.99 versus 0.46–0.66. Stacking `draft-mtp,ngram-mod` added variance and no gain.
- **Harness fixes:**
  - pi's llamacpp provider was silently dropping thinking levels, so every session ran at xhigh.
  - The sampler was on the instruct preset; switched to the thinking preset.
  - Added the reasoning budget with a soft wrap-up message.

### 2026-08-31 to 09-02: upstream catches up

- Upstream #27909 tuned Strix Halo mat-vec for batch 5–8, the speculative-verify widths: +13% rewrite and much
  tighter variance.
- **#28123 put `qwen4exp` in `llm_arch_supports_rs_rollback`.** That gave true in-place recurrent rollback with no
  checkpoint save/restore, and novel code went from about 29 to about 40 t/s.
- The PR #28243 finalized MTP layout let us use Unsloth's MTP head: acceptance 0.99, 46–50 t/s greedy.
- `--lazy-mode on-direct` (#28136, later replaced by `on`) gave +20% cold-cache prefill.

### 2026-09-06: flag sweep (IQ4_XS era)

- **n_max:** 4 → 52.9, 5 → 53.8, 6 → 52.6, **7 → 56.9**, 8 → 29.7 (collapse: verify batch 9 left the mat-vec path).
- `-ub 2048 -b 2048`: prefill +8%.
- `--no-host`: no difference. q8_0 KV: neutral at short context.
- UD-Q4_K_XL on *plain upstream* was 5% **slower** than IQ4_XS, because 77 GB resident versus 66 GB means more
  bandwidth. (That reversed once the fork's fused kernels arrived; see 11-09.)

### 2026-09-15 / 09-23: long-context work

- PR #28699 pooled-key cache: **+33% at 60k** with identical greedy text.
- Upstream IQ4_XS/IQ3_S MMQ kernels (#28415, #28822) plus llama_file direct reads (#29030): prefill +27–31%.
- Best of that era: 57.8 / 44.2 short, 49.5 / 36.4 at 60k, prefill 389 t/s.

### 2026-11-06: master rebase (1039 commits)

- MTP was merged upstream (#29761). Master has its own k-pool incremental indexer cache.
- We needed one local fix: a `GGML_ASSERT(buffer)` crash in kpool `set_input` with draft-mtp. Upstream #30592
  covers it.
- Ported Vulkan picks (MMVQ Q8_0 reuse for 9–16 cols, FA shmem staging, a density gate for MUL_MAT_VEC_ID):
  60.0 / 46.4 short, prefill 498.
- **mesa-git 27.0-devel RADV was slower than Mesa 26.2.6** (52.4 vs 60.9). Stay on stable Mesa.

### 2026-11-06: Unsloth "Dynamic v3.1" IQ4_XS re-quant: 2.5× slower

- 24.4 / 19.5 t/s, prefill 84–93, versus 60.0 / 46.4 and prefill 300 on v3.0. Same build, same acceptance.
- The cause is the expert tensor types. v3.1 uses IQ3_XXS / IQ2_S / IQ4_NL / Q5_0 / Q2_0, which mostly have no fast
  Vulkan path. v3.0 used IQ4_XS / IQ3_S, which do have MMQ/MMVQ kernels.

### 2026-11-09: switch to halo-box/strix-llama.cpp + UD-Q4_K_XL (RUN14)

| stage | short | 60k | pp 3.4k | pp@60k |
|---|---|---|---|---|
| upstream master + picks, IQ4_XS | 63.2 / 47.1 | 50.5 / 35.9 | 518 | 354 |
| strix fork, IQ4_XS | 57.6 (63.4 on re-run) / 46.9 | 54.2 / 37.7 | 665 | 708 |
| upstream master + picks, Q4_K_XL | 61.5 / 44.2 | 50.8 / 34.8 | 539 | 360 |
| **strix fork, Q4_K_XL** | 62.7 / 45.0 | **55.2 / 38.3** | **859** | **864** |
| strix fork, Q4_K_XL, `--spec-draft-adaptive` | 60.2 / 42.0 | — | 872 | |

- The fork's QSA fusions are quant-independent: prefill at 60k is 2× even on IQ4_XS.
- Its fused MoE kernels only fire on q4_K/q5_K/q5_1 experts, hence the extra win on Q4_K_XL.
- Prefill now **does not degrade with depth**.
- Raw log: [`results/run14-2026-11-09.txt`](results/run14-2026-11-09.txt).

### 2026-11-26: fork refresh (1271 commits) + open PRs (RUN16)

| stage | short | 60k | pp 3.4k | pp@60k |
|---|---|---|---|---|
| fork 11-09 (prev prod) | 64.2 / 43.6 | 55.5 / 38.2 | 914 | 926 |
| fork head 1da4f8e50 | 64.9 / 46.3 | 56.8 / 38.7 | 910 | 936 |
| **head + PR #255 + PR #310 (this branch)** | 64.0 / 46.2 | **57.3 / 38.4** | **1032** | **1078** |
| this branch, n_max 8 / 10 / 12 | 57.9/44.4, 56.3/42.3, 53.0/45.2 | | 1047 / 868 / 1006 | |
| this branch, `shared-` MTP draft | 61.5 / 41.8 | | 822 | |
| fork head + q8_0 KV (RUN15) | 63.5 / — | | 744 | 591–767 |

Short-context greedy text was byte-identical across all three builds.
Raw log: [`results/run16-2026-11-26.txt`](results/run16-2026-11-26.txt).

---

## Rejected

| tried | result |
|---|---|
| `--spec-draft-n-max` 8, 10, 12 | −10 to −15%. Batch 8 is the sweet spot on gfx1151 Vulkan. |
| `--spec-draft-p-min` 0.0 / 0.3 / 0.5 | 0.0: rewrite +3%, novel −6%. Others worse. Keep 0.7. |
| Adaptive draft length (`--spec-draft-adaptive`, upstream #27210 port) | −3 to −7%. A fixed 7 with high acceptance is better. |
| `shared-` MTP draft (borrows trunk embeddings) | −4% rewrite, −10% novel, −20% prefill. |
| q8_0 K/V cache | Neutral decode, **−20 to −35% prefill**. Only useful if you are short on memory. |
| ngram-mod stacked on MTP | High variance; long rejected tails burn verify compute. |
| Upstream rejection sampling (#27694) | Wash. |
| Unsloth Dynamic v3.1 IQ quants | 2.5× slower on Vulkan (expert types without fast kernels). |
| UD-IQ4_XS v3.0 (on the fork) | Loses to Q4_K_XL by about 2% decode at 60k and 22–29% prefill. |
| mesa-git RADV 27.0-devel | −14% decode. |
| `--no-host` | No difference. |
| `-np 4` | −7% decode. |
| Our own extra Vulkan patches (split-k + inject decomposition) on top of the finalized MTP PR | Changed borderline greedy tokens into lower-acceptance trajectories and erased the median gain. Upstream/fork equivalents replaced them. |
| ROCm/HIP builds | Slower for mixed workloads (lower acceptance in that branch); HIP only won verbatim-copy rewrites. |
| FP4 quants (ROCmFP4 / "STRIX_LEAN" from other Strix labs) | Published numbers: ~28 t/s decode, 240–385 prefill. gfx1151 has no FP4 hardware, so it is emulated; at the same ~4.5 bpw as Q4_K_XL there is no bandwidth advantage left. |

---

## Key learnings

### Decode is bandwidth-bound, but dispatch count matters more than you think
Big mat-vecs already ran at 205–235 GB/s, close to the roughly 256 GB/s UMA ceiling. The largest single win of the
whole project, 23 to 34 t/s, came from removing **tiny dispatches**: thousands of 4-workgroup kernels that blocked
overlap. Profile with `GGML_VK_PERF_LOGGER=1` and look for high-count, low-bandwidth ops, not just the big ones.

### Speculative decoding on Vulkan: batch width 8 is a cliff
The verify batch is n_max + 1. On gfx1151 the mat-vec path handles up to 8 columns well. At 9 and above you fall back
to GEMM-ish paths, and even with the fork's 9–16 column work it is slower. Therefore n_max = 7, fixed.

### On hybrid (recurrent) models, speculation lives or dies by rollback cost
Restoring the delta-net state and PLE history after every partial reject made MTP slower than no drafting at all.
Once in-place recurrent rollback landed (upstream #28123), MTP roughly doubled throughput. If you see
`speculative replay stalled` or decode collapsing to 1–13 t/s, your build lacks cheap rollback.

### Quant *types* matter more than bits
Dump the tensor types before switching quants:
```bash
python3 gguf-py/gguf/scripts/gguf_dump.py model.gguf | awk '/ffn_(gate|up|down)_exps/{print $NF}' | sort | uniq -c
```
- Same nominal "IQ4_XS" at a similar size was 2.5× apart depending on whether the expert types had Vulkan
  integer-dot kernels.
- The fork's fused kernels need q4_K/q5_K/q5_1 experts.
- A slightly bigger file with fast kernels beats a smaller file with slow ones.

### Draft head: match the target quant, use the self-contained head
A Q4_K_M MTP head gets higher acceptance than Q8_0 against a ~4-bit target, because the errors are correlated. The
`shared-` head (embeddings borrowed from the trunk) saves under 1 GB and costs 4–20%.

### Thinking models need the thinking sampler
temp 1.0 / top-p 0.95 / top-k 20. A lower temperature triggers think loops. Never let clients send `top_k: 0`
(a full-vocab CPU sort costs −18%).

### Prefill: ubatch 2048, f16 KV, and MTP-aware prompt processing
- On a ~3.4k prompt, prefill went 210 (09-06) → 300 → 500 → 860 → **1030 t/s**. The steps were upstream MMQ
  kernels, the fork's QSA fusions, Q4_K_XL fused MoE, and then PR #255.
- Once the drafter was loaded, the remaining prefill tax was the MTP head running on every prompt row; #255 removes it.

### Greedy text identity is your regression test
Every A/B hashes the generated text. When builds give identical text, the speed delta is real. When text diverges,
check whether it is a near-tie flip (one rounding change sends the trajectory elsewhere, and content trajectory
dominates throughput) or a real bug.

---

## Benchmarking method

1. **Power state first.** On battery, the Z13 drops to 18–30 W TDP: decode −30%, prefill −50%. **A weak USB-C charger
   can report "AC online" while the battery is draining**, and the EC then throttles the APU. One whole run was
   invalid because of this. `bench/run-ab.sh` refuses to start a stage unless the battery is charging or full and
   at 50% or more.
2. **Fixed profile.** 70 W PL1 / 86 W PL2 ("performance"). Record it in the log.
3. **Same prompts, greedy, thinking off, `cache_prompt: false`**, two reps per cell plus a 60k-context cell (filler
   code, then the task).
4. **Re-run the first arm at the end** to detect drift. The machine has unexplained fast/slow states, and thermal soak
   (83 °C APU after an hour) cost about 10% at the end of RUN16.
5. **Kill servers by exact binary pattern and verify the listener PID.** `pkill -x llama-server` does not match a
   renamed binary, so half a session of benches can silently hit the old server. `serve.sh` checks this.
6. **Don't `pkill -f <pattern>` from a script whose own command line contains that pattern.** It kills itself.
7. **Don't trust one run.** Deltas under about 3% are noise on this box. Interleave A/B/A when it matters.
8. **`git worktree move` breaks built binaries**, because the RUNPATH bakes in an absolute `build/bin` path. Rebuild
   after moving.

---

## Leads not yet tried

- strix fork PR #296: Vulkan GDN decode-chain fusion (the HIP version, #297, is merged).
- strix fork PR #276: QSA two-op quantized KV.
- strix fork PR #204: Vulkan EXL3 matmul. EXL3 4.05 bpw has the best KLD of any ~4-bit quant reported, but needs a
  separate ~104 GB download.
- `--spec-draft-mtp-pcum` (fork flag, untested).
- A persistent prompt cache across restarts (another lab's `--cache-disk-persist`). It would not change t/s, but it
  saves minutes of re-prefill after a restart in agent sessions.

---

## Files

| path | what |
|---|---|
| `start-llama.sh` | Production launcher. Paths via `MODEL` / `DRAFT` / `BIN` env. |
| `bench/serve.sh` | Starts a server with the base flags plus extras, waits for health, verifies the PID. |
| `bench/bench.py` | Decode bench: rewrite / novel / prose classes, acceptance, text hash, `--prefill N` for depth. |
| `bench/prefill.py` | Prefill bench (`--n 4096`). |
| `bench/filler.py` | Filler code (concatenated CPython stdlib source, PSF license) used to pad long-context prompts. |
| `bench/run-ab.sh` | A/B template with the power guard and the end-of-run drift check. |
| `results/` | Raw logs of RUN14 (11-09) and RUN16 (11-26). |

Credits: ggml-org/llama.cpp, the halo-box/strix-llama.cpp maintainers and contributors (PRs #255 and #310 included),
Nathanw1014 (MTP rollback trio), drluoto (ROCm reference and ngram-mod research), Unsloth (quants and MTP heads),
and the upstream PR authors cited above.
