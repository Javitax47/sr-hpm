# F8: MoE track — latency of a MoE with CPU experts (Qwen4-35B-A3B, 4–5 Dec. 2026)

Published as [patch/moe/](../../patch/moe/) (upstream llama.cpp 8ebee8b1). Lab paths (`~/srhpm_runs/...`) refer to the
reference machine.

Goal added to the project: besides decode tok/s, minimize latency in an ordinary multi-turn chat:
- **TTFT** of a turn: the time to process the new tokens (the user's message plus the chat template), with the
  history already cached;
- **time to first sentence**: TTFT plus the decode of the first ~15 tokens;
- **p95**: stalls from prompt-cache copies, page faults and memory pressure.

Measured on llama.cpp, not on SR-HPM: Qwen4-35B-A3B UD-IQ3_XXS with `--cpu-moe` decodes at 19-21 tok/s warm and
10-14 tok/s in the first turns after loading. 17 new tokens take 506-566 ms to process. With the RAM prompt cache
on, a turn sometimes stalled for 2.8-7.5 s, and once the server crashed.

## Model facts (read from the GGUF header)

- 41 blocks: 30 GDN and 11 attention layers (attention has an indexer).
- 256 experts, 8 used, plus a shared expert. Expert FFN 512, d_model 2048.
- Routed experts: 13.6 GiB at IQ3, ≈0.33 GiB per layer. Attention, GDN, shared experts and heads: ≈2 GiB.
- `per_layer_token_embd`, the n-gram table:
  - 10.7 GiB: 160M rows × 128 dims IQ4_NL, 72 bytes per row;
  - n-gram size 3, 8 heads per n-gram, 10,000,019 rows per head;
  - each token reads 16 scattered rows, ~1.2 kB in all, whose addresses depend only on the last 3 token ids.
- MTP: one nextn layer.

## Why a short turn costs ~0.5 s

17 tokens × 8 experts route to ~110 of the 256 experts in each layer. With the experts on the CPU, a 17-token batch
therefore reads ~40 % of all expert weights, ~5-6 GB at ~30 GB/s: 0.4-0.5 s, almost regardless of the token count.
On a dense model a short prefill costs about one decode pass. On a MoE it costs several, and that is the cost to
attack.

## Engine strategies (by expected gain)

L1. **Prefill ahead of the request.** Process the user's message while it is being written or spoken, so at send
    time only the last words and the template tail remain (~5-10 tokens instead of 20-60).
    - A request with the partial message and `max_tokens 1` with `cache_prompt` already does this. The 27B "typing"
      test in ideas_bench measured it.
    - For a hybrid model the slot must keep a recurrent-state checkpoint at the end of the partial. Otherwise an edit
      at the tail forces a recompute from the previous checkpoint.
    - SR-HPM side: a checkpoint at the end of every pre-processed prefix, and a cheap way to make one.

L2. **No prompt-cache stalls on hybrid models.** The RAM prompt cache copies 0.6-1 GB of state per request: KV, the
    recurrent state and the checkpoints. It does this synchronously, in the request's path.
    - Fix in the server: skip the save when the same slot will continue the conversation, and make the copy
      asynchronous or store only the newest checkpoint.
    - Mainly p95. Measure first with `--cache-ram 0` against the default.

L3. **Hot experts on the GPU, chosen by use.** `-ncmoe` moves whole layers. ~2.5 GB of free VRAM holds ~7 layers,
    17 % of the expert reads.
    - Better: per-expert placement by measured frequency, the FreeToken idea (E1 in F7). A short prefill then reads
      the routed experts that hit the GPU from VRAM instead of RAM.
    - Step 1: a stock `-ncmoe` sweep, measuring decode and 17-token prefill.
    - Step 2: log the router choices over the benchmark chats and see how skewed they are. Per-expert placement is
      worth building only if the top ~10 % of experts take far more than 10 % of the hits.

L4. **N-gram table prefetch.** The rows token t will read are known from token ids alone, before the forward pass.
    - Issue the reads ahead with `PrefetchVirtualMemory` on the 16 row pages, at high NVMe queue depth.
    - For prompt tokens: when the request (or the L1 partial) arrives.
    - During decode: for the MTP draft or the top-k candidates of the next token, while the current pass runs.
    - Targets the cold turns (10-14 vs 19-21 tok/s, i.e. ~25 ms of page faults per token) and p95 under RAM
      pressure.

L5. **Small-batch expert kernels on the CPU.** For a batch of 5-60 tokens, each routed expert should be read from
    RAM once and applied to all its tokens. Check that the CPU `mul_mat_id` path does this, and that it reaches the
    RAM bandwidth (the SR-HPM kernels did this for the dense 27B).

Not for latency: MTP speculation (30 % acceptance at 2 drafts; with 1 draft 17-20 vs 19-21 tok/s) and parallel
sequences.

## Measurement plan (own server on its own port, when the machine is free)

1. Baseline with stock flags: decode tok/s, and TTFT for 5/17/60 new tokens on a cached 4k history, `--cache-ram`
   on and off, p50/p95 over ~30 turns. Per-step breakdown with `GGML_SCHED_PROF`.
2. `-ncmoe` sweep (L3 step 1).
3. Router log for expert skew (L3 step 2).
4. Cold vs warm n-gram table: the first turns after loading, and turns under a RAM-filling load (L4 baseline).

## Results, 5 Dec. 2026: L5 done as a lossless IQ3 → 4-bit table repack (upstream 8ebee8b1)

Why it works: every 32-weight sub-block of IQ3_XXS is `scale · {±4, ±12, …, ±62}` and of IQ3_S `scale · {±1, ±3, …, ±15}`,
16 signed values. So a 4-bit index into a table holds them exactly. Only the per-block scale is rounded to fp16
(< 0.05 %). Stored as `block_iq4_nlx8` (8 rows interleaved, 4.5 bpw) and multiplied with the existing AVX2 IQ4_NL
8x8 kernels, given that table instead of IQ4_NL's: no per-weight grid lookups. MUL_MAT_ID runs groups of 4 tokens
of an expert through the 4-row GEMM (q8_0 activations gathered as block_q8_0x4), and the rest through GEMV.

- Code:
  - `ggml/src/ggml-cpu/repack.cpp` (`srhpm_*`), `repack.h`, `arch/x86/repack.cpp` (`ggml_gemv/gemm_lut4_8x8_q8_0`);
  - test `tests/test-srhpm-lut.cpp`;
  - published in `patch/moe/srhpm-moe.patch`.
- Opt-in, `SRHPM_IQ3_LUT=1`. Two placements:
  - **hybrid (default, used by the launcher):** the experts stay mmapped in their original format, so batches of
    ≥ `GGML_OP_OFFLOAD_MIN_BATCH` tokens still go to the GPU. The CPU uses repacked side copies built at the first
    use (the warmup), ~+11 GB of RAM.
  - **pure:** with `--no-host`, the experts are repacked in place in CPU_REPACK (no original kept). Big prompts then
    run on the CPU too (pp512 ~170 t/s, against ~366 with GPU offload).
- `SRHPM_IQ3_LUT=2` also repacks IQ4_XS. No gain (×0.9–1.2, the stock IQ4_XS kernel is already fast), so it is not used.

### Accuracy (test-srhpm-lut, NMSE against the f32 product of the dequantized weights)

| path | NMSE |
|---|---|
| stock IQ3 kernels (q8_K activations) | 4.5–5.1e-5 |
| LUT (q8_0 activations) | 2.8–3.0e-5 |
| hybrid side copy | identical to LUT |

The LUT path is closer to f32 than stock, because q8_0 has one scale per 32 activations.

### Speed

MUL_MAT_ID per op, experts from DRAM (Qwen4 shapes, 8 threads): ×1.2–2.0 at 1 token, ×1.5–2.0 at 5–17,
×2.0–2.7 at 60, ×1.2–1.9 at 512.

llama-bench, median of 5:

| config | tg128 | pp60 | pp512 |
|---|---|---|---|
| stock, -ncmoe 41 | 22.3 | 64 | 319 |
| LUT pure, -ncmoe 41 | 30.5 | 85 | 163 |
| stock, -ncmoe 35 | 26.8 | 77 | 366 |
| LUT pure, -ncmoe 35 | 33.3 | 94 | 174 |
| hybrid, -ncmoe 35, offload ≥128 | 32.2 | 67–100 | 292 |

pp5/pp17 in llama-bench are dominated by page warm-up right after a load: their samples keep rising. The chat
benchmark below is the reliable figure.

Chat turns (lat_bench: 30 turns on a cached 4k history, thinking off, Qwen's non-thinking sampling; s, p50 / p95):

| config | TTFT | first sentence | cold 5k-token prompt |
|---|---|---|---|
| stock, -ncmoe 35, ub 512 | 0.73 / 1.16 | 1.49 / 1.92 | 22.5 |
| stock, -ncmoe 35, ub 2048 | 0.65 / 1.18 | 1.50 / 1.98 | 12.0 |
| LUT pure, -ncmoe 35 | 0.53 / 0.92 | 1.02 / 1.54 | 39.4 |
| hybrid, -ncmoe 35, ub 512 | 0.53 / 0.85 | 1.11 / 1.49 | 31.6 |
| hybrid, -ncmoe 35, ub 2048 | 0.53 / 0.90 | 1.13 / 1.55 | 23.4 (first) / 9.0 (again) |

The hybrid's first big prompt after a start reads the mmapped originals back from the SSD: the side copies pushed
them out of the file cache. Once they are back, a 5k-token prompt takes 9 s. The cost is RAM: ~3 GB left free out of
32 with everything loaded. Other heavy programs evict the originals again, which makes the next long prompt slow.
Decode does not slow down, unless the side copies themselves get paged out.

Lab server: this build with `SRHPM_IQ3_LUT=1`, `GGML_OP_OFFLOAD_MIN_BATCH=128`, `-ncmoe 35`, `-b/-ub 2048` and
128k context. It uses 5.9 of the 6.1 GB of VRAM. Raw results: `~/srhpm_runs/q4lut/`, `~/srhpm_runs/q4hyb/`.

Next:
- prefill of big batches on the CPU (the pure mode's GEMM is only ×1.2–1.9);
- L3: a router-skew log to choose which experts live in VRAM;
- L1: prefill ahead of the request.

## Results, 5 Dec. 2026: L3 hot experts in VRAM (negative: kept -ncmoe 35)

**Router skew** (llama-imatrix per-expert counts, 40 layers × 256 experts, ~25k tokens each of Spanish chat text and
code). Share of the routed tokens covered by the k most used experts of each layer (in-sample):

| k | uniform | es→es | code→code | es→code | code→es | es+code→es | es+code→code |
|---|---|---|---|---|---|---|---|
| 16 | 0.06 | 0.41 | 0.40 | 0.12 | 0.11 | 0.33 | 0.32 |
| 32 | 0.13 | 0.57 | 0.57 | 0.21 | 0.22 | 0.47 | 0.50 |
| 64 | 0.25 | 0.75 | 0.76 | 0.33 | 0.41 | 0.66 | 0.69 |

The skew within a domain is strong, but the hot set depends on the domain. So a static hot set is weak, and the
upstream dynamic MoE cache (`--moe-cache-mib`, recency + frequency with a 128-token half-life) is the right tool.
No own implementation was needed.

**Upstream MoE cache vs whole layers on the GPU** (same ~1.7 GB of VRAM for experts). All runs use the hybrid LUT,
offload ≥128 and ub 2048. lat_bench, 30 turns; s, p50 / p95:

| config | TTFT short | TTFT long | first sentence, all | decode | cold 5k |
|---|---|---|---|---|---|
| -ncmoe 35 | 0.47 / 0.51 | 0.76 / 0.93 | 1.13 / 1.55 | 28.4 | 23.4 |
| --cpu-moe, cache 1700 MiB, cpu-share 0 | 0.57 / 0.67 | 1.07 / 4.18 | 1.34 / 1.90 | 26.7–30.5 | 38.9 |
| --cpu-moe, cache, cpu-share 1 | 0.41 / 1.07 | 0.90 / 1.24 | 1.15 / 1.81 | 29–32 | 28.7 |
| --cpu-moe, cache, cpu-share 0.75 | 0.46 / 0.67 | 0.85 / 1.40 | 1.15 / 1.67 | 30–31 | 40.9 |

- cpu-share 0 uploads the misses over PCIe and loses everywhere.
- With misses on the CPU (LUT), the first ~7 turns are slow while the cache fills. After that it ties with
  `-ncmoe 35`: short turns −15 % TTFT, long turns +15 %, decode +5–10 %. Cold prompts are worse.
- Why the gain is small: per layer the GPU and the CPU run one after the other. So taking ~40 % of the expert
  traffic off the CPU only saves part of a layer's time, and the extra GPU↔CPU work eats most of that.
- Kept: `-ncmoe 35`.
- The MTP layer (blk.40) does not take VRAM: without MTP speculative decoding it is not loaded at all.

Raw results: `~/srhpm_runs/skew/` (imatrix GGUFs), `~/srhpm_runs/q4cache/`.

## Results, 5 Dec. 2026: CPU prefill of chat-size turns (near the memory floor; one memory fix)

**Where the time goes.** Prompt time vs prompt length (llama-bench, hybrid LUT, `-ncmoe 35`, offload ≥128, ub 2048;
ms, median of 5):

| T | 1 | 2 | 4 | 8 | 16 | 24 | 32 | 48 | 64 | 96 |
|---|---|---|---|---|---|---|---|---|---|---|
| stock | 76 | 118 | 151 | 258 | 299 | 511 | 456 | 733 | 728 | 858 |
| hybrid LUT (after the fix below) | 230 | 201 | 214 | 257 | 368 | 299 | 347 | 587 | 509 | 698 |

- The "fixed ~340 ms" seen in the server is not a fixed overhead. With 8 of 256 experts per token, T tokens touch
  1−(1−8/256)^T of all CPU experts: 47 % at T=20, 65 % at T=33, 91 % at T=76.
- The CPU experts are 28 G weights (35 layers × 805 M), 15.9 GB as 4.5-bpw LUT copies. At ~38 GB/s, a
  20-token turn must read ~7 GB, so ~190 ms is the floor for the experts alone.
- At these sizes stock IQ3 (3.06 bpw, compute-bound at ~11 Gw/s per core) and the LUT (bandwidth-bound) land close
  to each other. The GPU path is worse: uploading ~7 GB over PCIe 3.0 x8 takes ~1 s.
- So a short-turn prefill on this laptop cannot get much below ~0.3 s of expert work without reading fewer bytes,
  which means lossy compression. That is out of scope.

**Memory fix (kept).** In llama-bench the hybrid was slower than stock for T ≤ 16, with 1.3 s spikes.
- Cause: the 15.9 GB of side copies plus the 11 GB of mapped originals left 0.6 GB available, and Windows wrote
  side copies out to the page file (page file grew 1.7 → 4.5 GB).
- Fix: once a side copy exists, its original is dropped from the working set (`VirtualUnlock` on unlocked pages;
  `MADV_COLD` on Linux). The originals stay as file cache for the GPU path.
- After the fix, 7 GB stays available, the page file does not grow, and the spikes are gone: pp1 211 → 121 ms and
  pp8 417 → 278 ms in the pp/tg runs.
- Also: thread 0 looks up the side copy once per op; it no longer hashes the original bytes on every op.

Server lat_bench, 30 turns; s, p50 / p95:

| config | TTFT short | TTFT mid | TTFT long | all TTFT | first sentence, all | cold 5k |
|---|---|---|---|---|---|---|
| hybrid ub2k, before | 0.47 / 0.51 | 0.53 / 0.63 | 0.76 / 0.93 | 0.53 / 0.90 | 1.13 / 1.55 | 23.4 |
| hybrid ub2k, after the memory fix | 0.46 / 0.66 | 0.56 / 0.73 | 0.81 / 1.01 | 0.57 / 0.88 | 1.18 / 1.62 | 29.5 |

- The server results are the same within noise: the server alone was not under memory pressure.
- The fix matters when RAM is tight, for example with a browser or Unity open.
- The cold 5k prompt is slower in this run (the originals come back from the file cache or the SSD). Earlier, the
  same config measured 23.4 s on a first run and 9.0 s on a second, so this is within its spread.

Raw results: `~/srhpm_runs/prefill/` (sweeps, pp/tg runs, memwatch logs), `~/srhpm_runs/q4rel/`.

## Results, 5 Dec. 2026: L1 + L2 done in the server (checkpoints off the critical path, prefill while typing)

**Finding: a 20-token chat turn was 3 decodes and 3–4 state copies.** For a hybrid model, llama-server splits the
prompt to place recurrent-state checkpoints: at the start of the last user message and 4 tokens before the end.
Each split is a separate decode, and each checkpoint is a ~63 MB GPU→RAM copy (~30–40 ms). On this MoE every
decode re-reads most routed experts. The verbose log of one turn:
29 ms copy → 3 tokens (112 ms) → 43 ms copy → 13 tokens (241 ms) → 32 ms copy → 4 tokens (~100 ms) = 558 ms.

**Changes** (`tools/server/server-context.cpp`, active with `SRHPM_CKPT_TAIL=N`):
- **One batch per chat turn.** If ≤ N prompt tokens remain, the prompt is not split for checkpoints.
- **Checkpoint after the answer.** The state at the end of an answer is saved right after the answer is sent,
  while the user reads. The next turn's start then needs no copy.
- **Thinking on** (the prompt ends in an open `<think>`):
  - Clients drop the reasoning from the history, so the next turn diverges at the end of this prompt.
  - That state is saved right after the first token is sent, not after the answer.
  - The thinking-mode check confirmed the restore works. The reprocessed tokens are the previous answer, which has
    moved to a new position and has to be reprocessed anyway.
- **L1, prefill while typing.** A request with `"srhpm_prefill": true` (and `max_tokens 1`) cuts the prompt at the
  end of the last user message's text, minus 3 tokens (the last word may tokenize differently once completed),
  without the template tail.
  - The complete message then continues from that state, with no restore.
  - The greedy answer is identical to a regenerate's.
  - `lat_bench --typing 0.4,0.8` simulates the client.
- `-ctxcp 8`: 8 states of ~63 MB, instead of 32 (2 GB of RAM).

**RAM trade-off, kept opt-in** (`SRHPM_RELEASE_ORIGINALS=1`): drop the mapped IQ3 originals from the working set,
both after the side copies are built and after uploads to the GPU.
- It stops Windows paging out the side copies, but the next large prompt reads the originals back from the disk:
  - pasted 1.4k tokens: 3.6 → 12.8 s;
  - cold 5k: 24 → 45–55 s.
- So it is off by default.

**Final lat_bench** (30 turns on a cached 4k history, thinking off, Qwen sampling; s, p50 / p95):

| config | TTFT | TTFT short | first sentence | decode tok/s | pasted 1.4k | cold 5k |
|---|---|---|---|---|---|---|
| stock (upstream, same flags) | 0.70 / 1.31 | 0.58 / 0.64 | 1.59 / 2.17 | 21.5–23.4 | 3.13 | 12.1 |
| SR-HPM | 0.35 / 0.63 | 0.24 / 0.26 | 0.70 / 1.15 | 27.0–29.2 | 3.32 | 23.9 |
| SR-HPM + prefill while typing | **0.22 / 0.27** | 0.18 / 0.24 | **0.66 / 0.90** | 28.1–28.8 | 3.26 | 20.8 |

- vs stock: TTFT −50 % / −52 %, and with typing −69 % / −79 %. First sentence −56 % / −47 % (typing −58 % /
  −59 %). Decode +25–30 %.
- Worse: the first 5k prompt after start (12 → ~21–24 s). The originals the GPU path needs compete with the 16 GB
  of side copies for RAM. Pasted prompts during a chat are on par with stock.
- L4 (n-gram table prefetch): upstream already prefetches the PLE rows (`llama_prefetch_rows` with
  `PrefetchVirtualMemory`, `-lzm on`). Nothing was added. Under the RAM pressure of the hybrid, ~300–500 disk
  reads/s remain during chat; their cost was not isolated.
- L2 as first written (synchronous RAM prompt-cache saves) stays avoided with `--cache-ram 0`. The checkpoint
  copies above were the stall on this model.
- MTP speculation: measured negative before (see the strategies list), not pursued.

Raw results: `~/srhpm_runs/l1/` (verbose probes), `~/srhpm_runs/q4final*/`, `~/srhpm_runs/q4think/`.

## Launcher and other models (5 Dec. 2026)

**Launcher (`python -m srhpm.launch`, MoE track).** Instead of a fixed `-ncmoe`, upstream `--fit` places the experts.
Its default 1 GiB VRAM margin kept only 1–2 layers' experts on the GPU (4.2 of 6 GB used); with `-fitt 256` it keeps
5 (36 layers' experts on the CPU, 4.96 GB used at 32k context), next to the measured `-ncmoe 35`. A tensor override
(`-ot`) turns `--fit` off, so the launcher no longer passes `-ot per_layer_token_embd=CPU`: that tensor is an input
tensor and is on the CPU already. The IQ3 copies are enabled when 1.5× the IQ3 expert bytes plus the other resident
weights (the per-layer embedding table excluded: read on demand) leave 4 GiB of RAM.

**Checkpoint change on another architecture.** LFM3-VL-2B (dense, short-conv + sliding-window attention, fully on
the GPU): time to first token 0.06 → 0.03 s, decode unchanged (~174 tok/s), first sentence about the same. The change
removes decodes and state copies per turn, so the gain is the cost of those: large with CPU experts, ~30 ms here.

**Applicability.**
- IQ3 table kernels: only IQ3_XXS / IQ3_S experts (16 signed values per sub-block). Q4_K, IQ4_XS and others gain
  nothing (IQ4_XS tried: ×0.9–1.2).
- Checkpoint change: every model for which llama-server keeps context checkpoints (recurrent, conv, SWA). Plain
  attention models have none, so nothing changes.
- End-of-prompt checkpoint with reasoning on: detects an open `<think>` tag in the last 16 tokens (pieces joined,
  since the tag can span tokens). Other reasoning formats get the after-answer checkpoint only.
- No other MoE model was on hand to measure.
