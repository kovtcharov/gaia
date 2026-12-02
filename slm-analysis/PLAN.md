# Small-model plan: what could replace Gemma-4-E4B at half the size

Date: 2026-11-20 · Machine: GMKtec EVO-X2, Ryzen AI MAX+ 395, Radeon 8060S, 64 GB · llama.cpp Vulkan build 11393 (the binary GAIA's Lemonade runs)

## The bar

- **Baseline:** `Gemma-4-E4B-it-GGUF` Q4_K_M, 4.98 GB of weights (5.97 GB with its vision projector). GAIA's default on every PC that cannot hold Qwen3.6-35B.
- **Size cap:** a candidate's GGUF must be **2.49 GB or less** (half the baseline weights). Smaller is better.
- **Capability bar:** it must do what GAIA asks of Gemma: call tools natively from the flagship's real prompt and 29-tool core schema, stay grounded in documents, follow output formats, and hold a multi-step tool loop.

## Candidates

Sizes are the exact file sizes on Hugging Face. Where Q4_K_M fits the cap it is used; otherwise the largest quant that fits.

### In the cap (tested and ranked)

| # | Model | Quant | Size | % of baseline | Released | Why it is here |
|---|---|---|---|---|---|---|
| 1 | Qwen3.5-4B (unsloth) | UD-Q3_K_XL | 2.44 GB | 49% | Mar 2026 | Most-cited sub-4B agent model; vendor BFCL-V4 50.3 |
| 2 | Phi-4-mini-instruct (unsloth) | Q4_K_M | 2.49 GB | 50% | Feb 2025 | Strongest older reasoning model at this size |
| 3 | Gemma-4-E2B-it (unsloth) | Q3_K_S | 2.45 GB | 49% | Apr 2026 | The baseline's little sibling, same family |
| 4 | Gemma-4-E2B-it QAT (unsloth) | UD-Q2_K_XL | 2.19 GB | 44% | Jun 2026 | Quantization-aware build made for this size |
| 5 | Nanbeige4.2-3B (bartowski) | IQ4_XS | 2.44 GB | 49% | Jul 2026 | Reasoning-tuned 3B |
| 6 | Granite 4.2 3B (IBM) | Q4_K_M | 2.24 GB | 45% | Aug 2026 | Built for tool calling and RAG, Apache 2.0 |
| 7 | Ministral-3-3B-Instruct (unsloth) | Q4_K_M | 2.15 GB | 43% | Dec 2025 | Native function calling, Apache 2.0 |
| 8 | Raon-1-nano (KRAFTON) | Q4_K_M | 2.08 GB | 42% | Nov 2026 | Newest release in the class |
| 9 | SmolLM3-3B (ggml-org) | Q4_K_M | 1.92 GB | 39% | Jul 2025 | Open, long-context 3B |
| 10 | Spark-X2.6-1.7B (XHToken) | Q4_K_M | 1.77 GB | 36% | Oct 2026 | New 1.7B, heavily downloaded family |
| 11 | Qwen3.8-2B distill (empero-ai) | Q4_K_M | 1.31 GB | 26% | Aug 2026 | Community distill of Qwen3.8 into the 2B body |
| 12 | Qwen3.5-2B (unsloth) | Q4_K_M | 1.28 GB | 26% | Feb 2026 | Vendor BFCL-V4 43.6 at a quarter the size |
| 13 | LFM3-1.7B (LiquidAI) | Q4_K_M | 1.10 GB | 22% | Oct 2026 | Liquid's newest; a Lemonade catalog model |
| 14 | LFM2.5-1.2B-Instruct (LiquidAI) | Q4_K_M | 0.73 GB | 15% | Jan 2026 | Fast sub-1 GB option |
| 15 | Qwen3.5-0.8B (unsloth) | Q4_K_M | 0.53 GB | 11% | Mar 2026 | The floor: how small still works |

### Over the cap (reference only, not ranked as replacements)

| Model | Quant | Size | Why |
|---|---|---|---|
| Gemma-4-E4B-it | Q4_K_M | 4.98 GB | The baseline every score is compared to |
| Gemma-4-E2B-it | Q4_K_M | 3.11 GB | Shows what squeezing E2B under the cap costs |
| Qwen3.5-4B | Q4_K_M | 2.74 GB | Shows what squeezing Qwen3.5-4B under the cap costs |

### Left out, and why

- **Over the cap at every useful quant:** Nemotron-3.5-Bolt-E4B (3.5 GB+), Spark-X2.6-4B (3.54 GB), Ling-3.0-tiny (4.82 GB), Qwen3.8-4B distill (2.78 GB), Gemma-4-E4B QAT Q2 (3.22 GB).
- **Superseded by a tested successor:** Qwen3-4B/1.7B/0.6B, Gemma 3 4B/1B/270M, LFM2, Llama 3.2 3B/1B, SmolLM2, Granite 4.0/4.1.
- **Not chat models or fine-tunes of a tested base:** uncensored and abliterated variants, coder fine-tunes, FunctionGemma.

## How each model is tested

One model at a time, on a private `llama-server` (same binary and flags Lemonade uses: `--jinja`, 64K context, Vulkan GPU). GAIA's own Lemonade is not touched. Temperature 0, fixed seed.

| Suite | What it measures | Scoring |
|---|---|---|
| Speed | Load time; time to first token, prompt and generation tokens/s at a short, ~8K and ~20K-token prompt | Measured |
| Tool calling | 12 cases: pick the right tool, typed arguments, no-tool restraint, parallel calls, error recovery, multi-step loop | Automatic |
| GAIA flagship | 8 requests sent with the real flagship system prompt and its 29 core tool schemas (~13K tokens) | Automatic |
| Reasoning | 12 short problems with one right answer | Automatic |
| Instructions | 8 format and constraint checks: JSON schema, bullet counts, word limits | Automatic |
| Grounding | 6 questions over a long document with planted facts, one unanswerable | Automatic |
| Coding | 4 small functions run against hidden tests | Automatic |
| Summary and multi-turn | A summary's fact coverage; recalling a detail after several turns | Automatic + read by hand |

Resources are sampled every 0.5 s for the whole run: process RAM, GPU dedicated and shared memory, GPU and CPU utilisation.

## Ranking

A candidate's **capability score** is the weighted pass rate: GAIA flagship 25%, tool calling 25%, grounding 15%, reasoning 10%, instructions 10%, coding 10%, summary and multi-turn 5%. A model that cannot emit a native tool call is marked **not usable** whatever else it scores. Rank is by capability relative to the baseline, then size, then speed.

## Iteration

1. Round 1: every model, every suite.
2. Round 2: re-run the leaders at three seeds and temperature 0.7 to check a lead is not noise; test thinking on and off where the model has it.
3. Round 3: any quant question round 1 raises (for example, is a 3-bit 4B better than a 4-bit 2B).
4. Report, with outputs read by hand for every failure pattern.
