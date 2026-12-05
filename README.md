# SR-HPM — llama.cpp add-ons for models that do not fit in your GPU

**SR-HPM** = **S**peculative verification on **R**AM-resident weights for **H**eterogeneous **P**C **M**emory.

SR-HPM is a set of training-free patches for [llama.cpp](https://github.com/ggml-org/llama.cpp), plus a Python
launcher, for ordinary PCs whose GPU is too small for the model. It does not change the model or its outputs. It
changes how fast the tokens come out. Two tracks, each a patch on its own llama.cpp commit:

| Track | For | What it does | Reference result (RTX 3060 Laptop 6 GB, Ryzen 7 5800H, 32 GB DDR4) |
|---|---|---|---|
| **dense** ([patch/](patch/)) | dense models larger than the VRAM | speculative drafts verified on the CPU with kernels built for 2–8 tokens | Qwen3.8-27B: **2.7 → 9.6–10.2 tok/s** decode |
| **moe** ([patch/moe/](patch/moe/)) | MoE models with experts on the CPU, hybrid (recurrent) models in chat | lossless 4-bit IQ3 expert kernels; chat turns in one batch with state checkpoints off the time to first token; prefill while typing | Qwen4-35B-A3B: **time to first token −50 %** (−69 % with prefill while typing), **decode +25–30 %** |

📄 **Paper (both tracks):** [paper/srhpm.pdf](paper/srhpm.pdf) · 🌐 **Site:** https://javitax47.github.io/sr-hpm/

### What SR-HPM is and is not

It is **not a universal plug-in for any inference engine**. The speed comes from changes inside llama.cpp's CPU
kernels, scheduler and server, so it needs the patched llama.cpp. It is **not model-specific** either: every technique
applies to a class of models (an architecture, a quantization type, a placement), listed in the
[applicability table](#which-models-applicability). What works with **any** engine or app:

- **The server is a standard OpenAI-compatible `llama-server`.** Any client or harness (LangChain, LlamaIndex,
  Open WebUI, Continue, n8n, Qwen Code, your own code) uses it unchanged. See [Using it from your app](#using-it-from-your-app-or-pipeline).
- **Shorter answers.** A one-line system prompt cuts the time you wait by 46–61 % on any engine
  ([details](#shorter-answers-the-biggest-lever-on-the-time-you-wait)).
- **Prefill while typing.** The client sends the message while it is being typed. Any server with a prompt cache gets
  part of the gain. The SR-HPM server gets all of it ([details](#prefill-while-typing)).
- **The benchmarks** in [bench/](bench/) talk to any OpenAI-compatible server: decode, turn latency (p50/p95),
  long contexts, realistic sampling.

## Results

**Dense track:** Qwen3.8-27B (12.4 GB at ~3.5 bpw):

| Configuration | Decode | Prompt processing | Quality vs Q8_0 |
|---|---|---|---|
| stock llama.cpp, `-ngl 17`, DFlash2 drafter | 2.7 tok/s | 220 tok/s | KLD 0.043 |
| **SR-HPM** (exact: greedy output identical to non-speculative decoding) | **9.6–10.2 tok/s** | 132 tok/s | KLD 0.043 |
| SR-HPM + large pages | +0–10 % ([details](#large-pages)) | — | KLD 0.043 |
| SR-HPM + `--relax 1.0` (lossy, opt-in) | ~10.4 tok/s | — | + 0.018 nats/token |

Decode: 10 short prompts, 200 greedy tokens each. Prompt processing: one 3.6k-token prompt. SR-HPM trades some prompt
speed (fewer layers' weights stream through the GPU per batch) for 3.6× faster decoding.

**MoE track:** Qwen4-35B-A3B UD-IQ3_XXS (256 experts, 8 active, 13.6 GiB of IQ3 experts; 30 of its 40 layers recurrent). Measured in
an ordinary chat: 30 turns of 5–60 new tokens on a cached 4k-token history, thinking off, Qwen's recommended sampling
(temp 0.7, top-p 0.8, top-k 20, presence 1.5). Seconds, p50 / p95. Same flags in every row (`-ncmoe 35`, `-b/-ub 2048`,
q8 KV cache):

| Configuration | Time to first token | Time to first sentence | Decode | Pasted 1.4k tokens | First 5k prompt after start |
|---|---|---|---|---|---|
| stock llama.cpp (upstream 8ebee8b1) | 0.70 / 1.31 | 1.59 / 2.17 | 21.5–23.4 tok/s | 3.1 s | 12.1 s |
| **SR-HPM** | **0.35 / 0.63** | **0.70 / 1.15** | **27.0–29.2 tok/s** | 3.3 s | 23.9 s |
| **SR-HPM + prefill while typing** | **0.22 / 0.27** | **0.66 / 0.90** | 28.1–28.8 tok/s | 3.3 s | 20.8 s |

The first long prompt after a start is slower: the IQ3 expert copies (+~11 GB of RAM) push the mapped originals,
which the GPU path reads, out of the file cache. Later long prompts are on par with stock.

In llama-bench (same placement): decode (tg128) 26.8 → 32.2 tok/s (+20 %); 60-token prompts 77 → 67–100 tok/s
(about the same); 512-token prompts 366 → 292 tok/s (**−20 %**). Decode gains less than on the dense track because
speculative verification does not help a MoE: every verified token activates other experts (MTP drafting measured
slower), so the gain comes only from reading the experts faster, and RAM bandwidth caps it. Quality is unchanged: the
IQ3 table kernels are exact up to an fp16 block scale, and their numerical error is slightly below stock's.

On a small hybrid model fully on the GPU (LFM3-VL-2B) the checkpoint change also applies: time to first token
0.06 → 0.03 s, decode unchanged (~174 tok/s). The gain scales with what one extra decode costs, which is large when
the experts are on the CPU and small when everything is on the GPU.

## Getting these gains: what each one needs

The launcher sets all of this from the GGUF and the machine. This section is for running llama-server by hand, for
checking why a gain does not show up, and for judging whether your setup is in range.

### Dense track

| Gain | Needs | Turn on | What reduces or cancels it |
|---|---|---|---|
| **3.6× decode** (2.7 → 9.6–10.2 tok/s), small-batch kernels + speculative verification | a dense model **larger than the VRAM**; a drafter with the same tokenizer (DFlash/DFlash2 best, or a small model of the family); x86-64 AVX2; CPU layers in IQ4_XS, IQ3_S, IQ3_XXS, Q3_K–Q6_K or IQ2_* | `GGML_SRV=1`, `GGML_SRV_C4=1`, `GGML_SRV_OFF=1`, `LLAMA_GPU_LAYERS` from `srhpm/placement.py`, `--draft` | a weak drafter (Spanish prose: ~6 tok/s); temperature 1: −9 %; reasoning on: 7.5 tok/s; other quant types fall back to stock kernels; a model that fits in VRAM gains nothing |
| Adaptive drafting (+7–10 %) | a drafter with a confidence signal (DFlash selector) | `SRHPM_DRAFT_KEEP=3`, `SRHPM_DRAFT_PEXT=0.9` | — |
| Lazy rollback snapshots (+4 %), split prompt processing (+35 % prefill) | hybrid recurrent model (Gated DeltaNet) | `SRHPM_GDN_DIRECT=1`, `SRHPM_GDN_LAZY=1` | `--parallel` > 1 (lazy mode is single-sequence) |
| dGPU co-verification (−2–4 % per pass) | Windows + CUDA, NVIDIA GPU, passes of 6+ tokens | `GGML_SRV_DGPU` share table (installer builds `srhpm_dgpu.dll`) | short passes (≤ 5 tokens): off by design |
| Large pages (+0–10 %) | Windows "Lock pages in memory" right (`scripts\grant_large_pages.ps1`), or Linux THP `madvise` | `GGML_LARGE_PAGES=1` | — |
| Long contexts (×4.4 decode at 100k tokens) | quantized KV cache | `SRHPM_FA_GQA=1`, `--kv-type q8_0` (and `--kv-ram` for 128k+) | time to first token still grows with the prompt (11 min at 100k) |
| Kernel-aware re-quantization (+5.7 %, same KLD) | a near-lossless source (Q8_0/BF16), ~16 GB free disk | `python -m srhpm.requant` | — |

### MoE track

| Gain | Needs | Turn on | What reduces or cancels it |
|---|---|---|---|
| **IQ3 expert kernels**: ×1.2–2.7 per expert product, decode 22 → 28 tok/s, TTFT −25–30 % | an MoE whose experts are **IQ3_XXS or IQ3_S** and do not all fit in VRAM; x86-64 AVX2; **free RAM ≈ 1.5 × the CPU experts' size + 4 GB** (Qwen4-35B-A3B: ~16 GB of copies in 32 GB) | `SRHPM_IQ3_LUT=1` with `GGML_OP_OFFLOAD_MIN_BATCH=128` (prompts of 128+ tokens keep running on the GPU; without it a 512-token batch runs on the CPU at ~170 instead of ~290–366 tok/s) | experts in Q4_K, IQ4_XS or other types: no effect. Not enough RAM: Windows pages the copies out and short turns get slower than stock. Other heavy programs open (browser, game engine) push the mapped originals out, so the next long prompt reads them from disk. The copies are built on first use (warm-up), so the first turn after a start is slow |
| **One decode per chat turn**: TTFT 0.70 → 0.35 s with the kernels, −30 ms on a small GPU-only model | a model with context checkpoints (recurrent, conv or sliding-window layers); **llama-server** (not llama-cli); the client resends the conversation with the earlier messages unchanged, `cache_prompt` on (the default) | `SRHPM_CKPT_TAIL=512`, `-ctxcp 8`, `--cache-ram 0` | plain attention models: nothing to save. Turns with more than 512 new tokens (pasted text) use stock splitting. A client that rewrites earlier messages (edits, truncation, summaries) makes the server reprocess from the change. Reasoning only detected as an open `<think>` tag |
| **Prefill while typing**: TTFT p50 0.35 → 0.22 s, p95 0.63 → 0.27 s | the above, plus a client that sends the partial message with `"srhpm_prefill": true`, `max_tokens: 1` on typing pauses; a chat template whose user turn ends with a control token | client side ([example](#prefill-while-typing)); `SRHPM_PREFILL_BACKOFF` (default 3 tokens) | sending on every key press (each request costs a decode); `--parallel` with several active conversations (a partial may land on another slot) |
| Long prompts in one upload (5k prompt: stock 22.5 → 12.0 s, SR-HPM 31.6 → 23.4 s) | experts that move to the GPU for big batches; VRAM for a 2048-token compute buffer | `-b 2048 -ub 2048` | — |
| Expert layers in VRAM | upstream `--fit` (default on); no `-ot` / `-ncmoe` of your own (they turn `--fit` off) | `-fitt 256` (256 MiB margin; the default 1 GiB left 1–2 layers instead of 5 on a 6 GB GPU) | other programs using VRAM (the margin is measured at start) |

**Measurement conditions** behind the MoE numbers: Qwen4-35B-A3B UD-IQ3_XXS, RTX 3060 Laptop 6 GB on PCIe 3.0 x8,
Ryzen 7 5800H, 32 GB DDR4-3200, Windows 11; q8 KV cache, flash attention, 8 threads, 32k context, one slot;
30 turns of 5–60 new tokens on a cached 4k-token history; thinking off; temp 0.7, top-p 0.8, top-k 20, presence
penalty 1.5; nothing else heavy running. With more RAM bandwidth (DDR5) the CPU part is faster for both stock and
SR-HPM; with more VRAM more experts move to the GPU and the CPU share, and with it the gain, shrinks.

## Quick start

**Windows** (Visual Studio 2022 C++ tools, CMake, Git, Python; optional: CUDA 12.x, LLVM):

```powershell
git clone https://github.com/Javitax47/sr-hpm
cd sr-hpm
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1              # dense track
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1 -Track moe   # MoE track
python -m srhpm.launch path\to\model.gguf --draft path\to\drafter.gguf --run
```

**Linux** (gcc ≥ 11 or clang ≥ 14, CMake, Git, Python; optional: CUDA 12.x):

```bash
git clone https://github.com/Javitax47/sr-hpm && cd sr-hpm
bash scripts/install_linux.sh                # dense track
bash scripts/install_linux.sh --track moe    # MoE track
python3 -m srhpm.launch path/to/model.gguf --draft path/to/drafter.gguf --run
```

Each installer clones llama.cpp at the track's pinned commit ([patch/UPSTREAM_COMMIT](patch/UPSTREAM_COMMIT),
[patch/moe/UPSTREAM_COMMIT](patch/moe/UPSTREAM_COMMIT)), applies the track's patch and builds it in
`llama.cpp-srhpm/` or `llama.cpp-srhpm-moe/`. Both tracks can be installed side by side.

The launcher reads the GGUF and the machine (VRAM, RAM, cores, large pages, OS), picks the track
(`--track auto`: the MoE build, when installed, for MoE models and for recurrent / sliding-window models that fit
in VRAM) and starts `llama-server` with an
OpenAI-compatible API on `http://127.0.0.1:8080`. Without `--run` it only prints the command and the reasons for
each setting. A drafter (`--draft`) only matters on the dense track.

<a id="large-pages"></a>**Large pages** (dense track, recommended): on Windows run `scripts\grant_large_pages.ps1`
as administrator once, then sign out and back in. On Linux enable transparent huge pages (`madvise`). The launcher
turns them on when available. On the reference laptop they gave +10 % in one A/B pair and a tie in the other.

## Using it from your app or pipeline

What SR-HPM runs is a standard `llama-server` with an **OpenAI-compatible API**, so anything that talks to OpenAI can
use it by pointing its base URL at the local server. The application does not need to know SR-HPM exists. Chat,
completions, streaming, JSON grammars and tool calls come from llama-server unchanged.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(model="local", messages=[{"role": "user", "content": "Hello!"}])
print(r.choices[0].message.content)
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}]}'
```

### Prefill while typing

A chat client can send the conversation with the **unfinished** message while the user types it (or while speech is
transcribed), with `max_tokens: 1` and `"srhpm_prefill": true`. The server processes it up to the last few words and
stops there, without the chat template's tail. When the user sends the message, only those words and the tail remain.

```python
client.chat.completions.create(model="local", max_tokens=1,
                               messages=history + [{"role": "user", "content": partial_text}],
                               extra_body={"srhpm_prefill": True})
```

- Call it on pauses in typing (e.g. 300 ms without a key press), not on every key press.
- A server without the patch ignores the field and processes the whole partial prompt plus the template tail. With a
  prompt cache that still saves part of the work. On a hybrid model the prefix may be thrown away when the message
  changes.
- Measured with `bench.lat_bench --typing 0.4,0.8` (two partial sends per message).
- With greedy sampling the answer was identical to the one without the partial sends.

### Where it fits

| | |
|---|---|
| ✅ Dense track: long generations from moderate prompts (assistants, code, writing, agents) | the decode speedup applies to every generated token |
| ✅ MoE track: chat and agents with many short turns | every turn waits less for its first token and decodes faster |
| ✅ A single user or a single pipeline worker | |
| ⚠️ Several concurrent requests on the dense track | `--parallel N` works (draft length per active sequence, `SRHPM_DRAFT_BY_SLOTS`), +18 % aggregate at 4 sequences; one sequence gets the full speed |
| ⚠️ Huge prompts with very short answers on the dense track | prompt processing is 130–170 tok/s vs ~220 in stock |
| ⚠️ The first long prompt after starting the MoE track | ~2× slower than stock (RAM trade-off, see [Limits](#limits)) |
| ⚠️ Prose where the drafter is weak (e.g. Spanish summaries), dense track | ~6 tok/s instead of ~10 |
| ➖ Models that fit in VRAM, embeddings / reranking | stock llama.cpp path: no gain, no loss |

Other programs built from a patched tree (`llama-cli`, language bindings) should pick up the CPU kernels with the
same environment variables. Only the server + launcher path is tested.

**Experimental:** `srhpm/fanout.py` is an OpenAI-compatible proxy that writes one long answer as several parts at the
same time (plan → parts → join) on a `--parallel` dense server. It only pays off where several sequences cost about
as much as one. It is not measured end to end yet.

## Which models (applicability)

Each technique, the models it applies to, and what was measured. "Expected" means the mechanism does not depend on
the model, but no other model of that class was on hand to measure.

| Technique | Track | Applies to | Measured on | Elsewhere |
|---|---|---|---|---|
| Small-batch CPU kernels + speculative verification | dense | dense GGUF models larger than the VRAM; types IQ4_XS, IQ3_S, IQ3_XXS, Q3_K–Q6_K, IQ2_* | Qwen3.8-27B | expected for any dense model with a drafter of the same tokenizer |
| Cost-aware layer placement, adaptive drafting, dGPU co-verification | dense | same; dGPU co-verification: Windows + CUDA | Qwen3.8-27B | expected |
| Lazy rollback snapshots | dense | hybrid recurrent models (Gated DeltaNet / Mamba-style layers) | Qwen3.8-27B | expected for the same layer types |
| Lossless 4-bit IQ3 expert kernels (`SRHPM_IQ3_LUT`) | moe | MoE models whose CPU experts are **IQ3_XXS or IQ3_S**, x86-64 AVX2 | Qwen4-35B-A3B | expected for any MoE with IQ3 experts; **no effect on other quant types** (IQ4_XS was tried: no gain) |
| One batch per chat turn, checkpoints off the time to first token (`SRHPM_CKPT_TAIL`) | moe | any model for which llama-server keeps context checkpoints: hybrid / recurrent / sliding-window attention | Qwen4-35B-A3B (−50 % TTFT), LFM3-VL-2B (−30 ms) | expected; the gain grows with the cost of one decode. **No effect on plain attention models** (no checkpoints) |
| Checkpoint at the end of the prompt with reasoning on | moe | templates that open reasoning with a `<think>` tag (Qwen, DeepSeek style) | Qwen4-35B-A3B | other reasoning formats fall back to the after-answer checkpoint |
| Prefill while typing (`srhpm_prefill`) | moe | any chat template whose user turn ends with a control token; needs client support | Qwen4-35B-A3B | expected |
| Concise system prompt | any engine | any instruction-tuned model | Qwen3.8-27B | expected |

What the launcher does with a model:

| Situation | What the launcher does |
|---|---|
| model fits in VRAM | everything on the GPU; with recurrent / conv / sliding-window layers, the MoE build for its chat checkpoints |
| **MoE that does not fit**, MoE track installed | upstream `--fit` keeps as many layers' experts on the GPU as fit (`-fitt 256`: 256 MiB margin instead of 1 GiB); IQ3 expert copies when there is RAM for them; batches of 128+ tokens to the GPU; `-b/-ub 2048`; `--cache-ram 0` |
| MoE that does not fit, only the dense track | experts on the CPU, the rest on the GPU (stock llama.cpp path) |
| **dense model that does not fit** | **the dense SR-HPM path** |

Speculative decoding on the dense track needs a **drafter** for the same tokenizer: a DFlash/DFlash2 drafter for the
model (best), or a small model of the same family (`--draft`). `python -m srhpm.requant` re-quantizes a dense model for
this layout (CPU layers read as few bytes as possible at the same quality) when you have a near-lossless source
(Q8_0/BF16) and ~16 GB free.

## Context window, sampling and thinking (dense track)

Measured on the reference laptop with Qwen3.8-27B (`q_speed1`), 10 prompts each:

**Context window** (`--ctx`, default 8192). Qwen3.8-27B accepts up to 262,144 tokens; only its 16 attention layers keep
a KV cache (64 KB per token in f16).

| Window | Decode, short prompts | Notes |
|---|---|---|
| 8k (default) | 9.6–9.7 tok/s | |
| 32k, f16 cache on GPU (`--ctx 32768`) | 8.7 tok/s (−10 %) | |
| 128k, q8 cache in RAM (`--ctx 131072 --kv-type q8_0 --kv-ram`) | 8.8 tok/s (−10 %) | ~4.4 GB of RAM for the cache |
| 262k, q8 cache in RAM | 6.6 tok/s (−32 %) | the drafter's own cache then fills the VRAM |

A q8 cache costs nothing measurable in quality (KLD to Q8_0: 0.0428 with q8 vs 0.0430 with f16), so use
`--kv-type q8_0` whenever the window is large. **What the window costs is the text actually in it**: decode slows down as
the conversation or document grows, because every verified token attends to the whole context on the CPU.

With a quantized cache, llama.cpp's CPU attention handled each (token, query head) row on its own and dequantized the
whole cache for every row — 24× the traffic for 4 verified tokens and 6 query heads per KV head. SR-HPM's grouped
attention (`SRHPM_FA_GQA`) reads each K row once per KV head and multiplies it in int8 (the same arithmetic as the
stock path, so the output is identical), and dequantizes each V row once:

| Tokens in context | Time to first token | Decode before | **Decode now** |
|---|---|---|---|
| 9.7k | 57 s | 3.4 tok/s | **5.2 tok/s** |
| 36k | 3.6 min | 1.5 tok/s | **4.1 tok/s** |
| 63k | 6.6 min | 0.7 tok/s | **≥ 2.5 tok/s** |
| 100k | 11 min | 0.5 tok/s | **2.2 tok/s** |
| 190k (262k window) | 29 min | 0.24 tok/s | not re-measured |

(long-context runs are summaries of Spanish text, where the drafter is weak; prompt processing stays at 110–170 tok/s;
the 63k figure is from an intermediate version that dequantized K.) In practice: windows up to 32–64k are comfortable;
beyond that, time to first token is what limits.

**Sampling.** Benchmarks are greedy. With temperature 1 (top-k 20, top-p 0.95, the web UI's values) decode drops ~9 %
(9.6 → 8.8 tok/s) because sampled tokens match the drafter less often. `--draft-sampling probabilistic` (the drafter
samples and the target verifies by rejection, which keeps the distribution exact) does not change that: 8.8–9.0 tok/s.

**Thinking.** With the model's reasoning mode on and temperature 1: 7.5 tok/s, 14 % fewer tokens per second than with
it off at the same temperature, because reasoning text is harder to draft (acceptance 0.53 vs 0.63), on top of the
extra tokens it writes. `--thinking off` turns it off server-wide.

## Shorter answers: the biggest lever on the time you wait

What you wait for is tokens ÷ speed. Asking the model to be brief cuts the tokens far more than it costs in speed, and
it works with **any engine**. Same 10 prompts, complete answers (up to 2000 tokens), greedy, thinking off, two rounds
(Qwen3.8-27B, dense track):

| System prompt | Tokens per answer | Decode | **Seconds per answer** |
|---|---|---|---|
| none | 563 | 10.2–10.6 tok/s | 56–58 s |
| concise¹ | 286 (−49 %) | 9.9–10.6 tok/s | **30–32 s (−46 %)** |
| caveman² | 194 (−66 %) | 9.8–10.2 tok/s | **22–23 s (−61 %)** |

¹ `Answer concisely: no preamble, no filler, no repetition, no closing summary. Keep code, numbers and technical terms exact.`
² `Respond terse like smart caveman. Drop articles, filler, pleasantries and hedging. Fragments OK. Short synonyms. Technical terms and code exact.`

The answers stayed correct in this set (arithmetic, proofs, code with docstrings and tests); what goes is the preamble,
the step-by-step decoration and the closing summary. Telegraphic text is slightly harder to draft (acceptance 0.71 vs
0.76), which costs 2–4 % of speed. Put one of these lines in your app's system prompt.

## How it works (short version)

**Dense track.** Decoding a dense model that does not fit in VRAM is bound by reading the CPU-side weights from RAM
once per token. Speculative decoding verifies several drafted tokens in one pass, so the same bytes serve several
tokens — but only if verifying *M* tokens costs about as much as verifying one. SR-HPM makes that true and removes
what else stood in the way:

1. **Small-batch CPU kernels (`GGML_SRV`).** Each weight block is decoded once and applied to all *M* tokens
   (vpmaddubsw/vpmaddwd), with sign-free paths for offset-coded types and a lossless 4-bit re-encoding (C4) of IQ3.
   Verifying 4 tokens costs ~1.1–1.2× one token instead of 2–3× in stock llama.cpp.
2. **Cost-aware layer placement.** The contiguous range of layers with the highest CPU cost per byte goes to the GPU,
   plus the output head when the drafter shares it.
3. **Adaptive drafting.** Keep 3 drafted tokens, extend up to 7 while the drafter is confident.
4. **Lazy rollback snapshots for hybrid (recurrent) models.** Two full states per pass plus exact rank-1 replay
   instead of one 64 KB state per head and token (+4 %).
5. **dGPU co-verification over PCIe.** The GPU is idle while the CPU layers run; it computes a share of their rows
   reading a pinned copy straight from RAM (zero copy). Only from 6 tokens per pass, where the CPU is compute-bound.
6. **GPU keep-alive, large pages, split prompt processing** (the recurrent op runs on the GPU in chunks while the
   CPU replays only the first token), and kernel-aware re-quantization.

**MoE track.** With the experts on the CPU, a short chat turn is bound by reading the experts its tokens route to:
with 8 of 256 experts per token, 20 tokens touch ~47 % of them.

1. **Lossless 4-bit IQ3 experts.** Every 32-weight sub-block of IQ3_XXS / IQ3_S holds 16 signed values, so a 4-bit
   index into a table holds them exactly (only the block scale is rounded to fp16). The CPU multiplies 8-row
   interleaved copies with llama.cpp's IQ4_NL kernels: no per-weight grid lookups, ×1.2–2.7 per expert product.
   The originals stay mapped, so prompts of 128+ tokens still run on the GPU. NMSE vs f32 is lower than stock
   (q8_0 activations).
2. **One decode per chat turn.** For hybrid models llama-server split each prompt at up to two places to save
   recurrent-state checkpoints (~63 MB copies): a 20-token turn was 3 decodes and 3 copies, 0.56 s on this MoE.
   SR-HPM decodes the turn in one batch and saves the state right after the answer is sent, while the user reads.
   With reasoning on, it saves the state at the end of the prompt right after the first token, because clients
   drop the reasoning from the history.
3. **Prefill while typing** (above).

Both tracks, including the ideas that did **not** work and why, are in the [paper](paper/srhpm.pdf). Lab notes:
[research/](research/) (the MoE track: [research/notes/F8_latency_moe.md](research/notes/F8_latency_moe.md)).

## Repository layout

| Path | Contents |
|---|---|
| [patch/](patch/) | dense track: `srhpm.patch` for llama.cpp and the upstream commit it applies to |
| [patch/moe/](patch/moe/) | MoE track: `srhpm-moe.patch` and its upstream commit |
| [srhpm/](srhpm/) | launcher (`launch.py`), host detection, layer placement, re-quantization, fan-out proxy (`fanout.py`) |
| [scripts/](scripts/) | installers for Windows / Linux (`-Track` / `--track`), large-page helper |
| [dgpu/](dgpu/) | CUDA kernels of the dGPU co-verifier (`srhpm_dgpu.dll`) and their tests |
| [bench/](bench/) | benchmarks for any OpenAI-compatible server: decode, turn latency, long contexts, realistic sampling, parallel sequences |
| [research/](research/) | experiment scripts and lab notes, including refuted hypotheses |
| [paper/](paper/) | the paper (LaTeX + PDF), dense track |
| [docs/](docs/) | the project site (GitHub Pages) |

## Environment variables (set by the launcher)

Dense track:

| Variable | Effect |
|---|---|
| `GGML_SRV=1` | small-batch CPU kernels |
| `GGML_SRV_C4=1` | lossless 4-bit re-encoding of IQ3 weights |
| `GGML_SRV_OFF=1` | sign-free kernels for offset-coded types |
| `GGML_SRV_DGPU=f1,...,f8` | share of rows the dGPU verifies for 1..8 tokens (Windows + CUDA) |
| `LLAMA_GPU_LAYERS=a,b,...,out` | exact set of layers (and output head) on the GPU |
| `GGML_CUDA_SRHPM_TUNE=1` | op offload only for large batches; per-type MMVQ/MMQ switch |
| `GGML_CUDA_KEEPALIVE=200` | 1-warp spin kernel that keeps the GPU clocked up |
| `GGML_LARGE_PAGES=1` | CPU weights on 2 MB pages |
| `SRHPM_FA_GQA=1` | grouped small-batch attention on the CPU |
| `SRHPM_GDN_DIRECT=1`, `SRHPM_GDN_LAZY=1` | in-place / lazy recurrent snapshots (hybrid models) |
| `SRHPM_DRAFT_KEEP=3`, `SRHPM_DRAFT_PEXT=0.9` | adaptive draft length |
| `SRHPM_DRAFT_BY_SLOTS=7,1,1,1,0` | draft length by number of active sequences (`--parallel`) |
| `SRHPM_RELAX=δ` | lossy relaxed acceptance (opt-in, `--relax`) |

MoE track:

| Variable / field | Effect |
|---|---|
| `SRHPM_IQ3_LUT=1` | CPU multiplies IQ3_XXS / IQ3_S experts from lossless 4-bit copies (~1.5× their size in extra RAM); `=2` also repacks IQ4_XS (no gain, not used) |
| `GGML_OP_OFFLOAD_MIN_BATCH=128` | (upstream) batches of 128+ tokens go to the GPU, smaller ones stay on the CPU |
| `SRHPM_CKPT_TAIL=512` | a prompt with ≤ 512 new tokens is decoded in one batch; the state is saved after the answer (with reasoning on: after the first token). Use with `-ctxcp 8` |
| `SRHPM_PREFILL_BACKOFF=3` | how many tokens before the end of the partial message a `srhpm_prefill` request stops |
| `SRHPM_RELEASE_ORIGINALS=1` | opt-in, off by default: drop the mapped IQ3 originals from the process's working set. Avoids paging when RAM is tight, but long prompts then read them from disk (5k prompt: 24 → 45–55 s) |
| `"srhpm_prefill": true` | request field: process a partial message up to its last words (see [Prefill while typing](#prefill-while-typing)) |

Launcher options beyond the model and drafter: `--track {auto,dense,moe}`, `--ctx`, `--kv-type {f16,q8_0,q4_0}`,
`--kv-ram`, `--thinking {auto,on,off}`, `--parallel`, `--draft-sampling {greedy,probabilistic}`, `--draft-max`,
`--relax`, `--retrieval`, `--vram-gib`, `--host`, `--port`.

Instrumentation for research: `GGML_SRV_PROF`, `GGML_OP_PROF`, `SRHPM_SPEC_PROF`, `SRHPM_PASS_LOG`,
`SRHPM_LATTICE_LOG`, `SRHPM_ACCEPT_LOG`, `GGML_SRV_DUMP_NAMES`.

## Limits

- **llama.cpp only.** Other engines (vLLM, ExLlama, MLX) and apps that bundle their own llama.cpp build (Ollama,
  LM Studio) do not get the kernels or the server changes. They do get the concise prompts and the benchmarks.
- Two tracks on two llama.cpp commits. They are not merged into one build yet, and neither follows upstream
  automatically: a newer llama.cpp needs the patch re-based.
- x86-64 with AVX2 for the fast CPU kernels; ARM falls back to stock llama.cpp.
- Dense track: one sequence gets the full speed; the dGPU co-verifier is Windows + CUDA only. Gains depend on the
  drafter: on prose where it is weak (e.g. Spanish summaries) decode drops to ~6 tok/s.
- MoE track: the IQ3 copies cost ~1.5× the CPU experts' size in RAM (~16 GB for Qwen4-35B-A3B; the launcher skips
  them when RAM is short). The first long prompt after a start is ~2× slower than stock. Other heavy programs can
  push the mapped originals out of RAM again. The memory release option is written for Windows (`VirtualUnlock`);
  on Linux it uses `MADV_COLD`, which was not measured.
- Tested hardware: one laptop (RTX 3060 Laptop 6 GB, Ryzen 7 5800H, 32 GB DDR4). Tested models: Qwen3.8-27B (dense),
  Qwen4-35B-A3B (MoE), LFM3-VL-2B (hybrid, checkpoint change only).

## About the name

The project started from a proposal called *Speculative Residual · Hierarchical Precision Memory* (kept in
[research/history/](research/history/)). Its audit refuted several of its pieces (a "holographic" context memory among
them); what survived and became the tool is speculative verification on the CPU over weights kept in RAM, on a
GPU + CPU memory hierarchy. The acronym was kept and re-read accordingly.

## License

MIT (see [LICENSE](LICENSE)). The patches modify llama.cpp (MIT); the vendored OpenCL headers are Apache-2.0
(Khronos).
