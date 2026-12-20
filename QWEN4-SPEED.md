# Can Qwen4 reach 200 tokens per second?

**On some Macs, yes. On a base M-series Mac, the reviewed evidence does not establish it.** Going from a reported 63 to 200 generated tokens/s requires **3.17×** throughput. Native multi-token prediction (MTP), a Qwen4-specific DFlash2 draft, and optimized kernels deserve testing—but none guarantees that jump on the same base chip.

Reviewed December 20, 2026 · [Field guide](https://sandeshbagmare.github.io/low-memory-llm-guide/) · [48 GB Mac setup](MACBOOK-M5-48GB.md) · [Repository](https://github.com/sandeshbagmare/low-memory-llm-guide)

This assessment concerns **Qwen4-35B-A3B**, 4-bit local inference where specified, and **one active generation stream**. The exact chip generation, RAM, model artifact and runtime behind the reported 63 tokens/s are unknown. No benchmark in this article was run on that Mac. Public sources were reviewed, not independently reproduced.

## Start with the evidence

| Source and evidence class | Configuration | Reported generation rate | What it establishes |
| --- | --- | --- | --- |
| [Base M4 user report](https://github.com/jundot/omlx/issues/6215) | M4, 32 GB; oMLX 0.8.6rc1; `mlx-community/Qwen4-35B-A3B-4bit`; Python context; 128 output tokens | Native MLX **41.57**, native + DFlash2 **42.27**, Splash + DFlash2 **62.80 tok/s** | Arithmetic means across matched 1K, 4K and nominal 8K prompt tests. Close to 63, not 200. Same named target/draft, different engines; repeats and raw results are not supplied for every configuration. |
| [HF/Qwen launch report](https://huggingface.co/blog/qwen4#llamacpp) | Apple M5; Q4 GGUF; llama.cpp; three MTP draft tokens | **22% faster** | A reported relative uplift, without an absolute rate or full timing protocol. Applying it hypothetically to 63 gives **76.9 tok/s**, not a forecast. |
| [M5 Max personal benchmark](https://github.com/soratronix/splash-qwen4-draft/tree/eafd9bb4e3a87d7395249c30376ad088c5232cd2) | M5 Max, 40 GPU cores, 128 GB; Splash 1.8.1; LM Studio-community 4-bit target + Inco DFlash2; low effort | Medians: prose **220**, refactor **243**, code **363 tok/s** | Five runs per task, short prompts. These are three task medians, not a universal sustained range. The no-draft reference uses another engine, so the whole gain is not attributable to drafting alone. |
| [M4 Max community upload](https://omlx.ai/benchmarks/performance/6bgmhhol) | M4 Max, 32 GPU cores, 36 GB; oMLX 0.8.7; oQ4e MTP | **90.7 tok/s** at 1K prompt, one stream; **201.5 aggregate** at batch 4 | An example of why a 200+ batch total is not 200 for one user. Context, mixed precision and concurrency matter. |
| [HF/Qwen GPU launch report](https://huggingface.co/blog/qwen4#sglang-and-vllm) | One H200 141 GB; BF16; dedicated Qwen4 images; two MTP draft tokens | Approximately **330 vLLM / 260 SGLang tok/s**, one request | A reported GPU route above 200. These are upstream results, not Mac estimates or a full independently reproduced protocol. |
| [vLLM primary benchmark](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b) | One B300; FP8; three MTP draft tokens; SPEED-Bench prompts; temperature 1, top-p .95, top-k 20 | **514 output tok/s per request** at concurrency 1 | Above 200 in the published serving setup. At concurrency 4 it reports 336 per request; do not confuse per-request and combined rates. |

**The M5 Max result is not a base-chip result.** Its raw records show the code-task median is about 363, while 414 is the maximum of five runs. Outputs differ in length and content. A separate same-target comparison in that source also finds runtime-dependent differences with the same DFlash2 draft. These are useful observations, not universal hardware purchasing guarantees.

The base-M4 issue's 16K run lacks matched native baselines and is excluded from its three-context mean. Its acceptance logs are from an earlier test; do not attach that acceptance percentage to the newer speed table.

## How speculative decoding helps

Ordinary decoding advances one token at a time. Speculative decoding proposes several tokens cheaply and lets the target verify them together. It helps only when the accepted work outweighs draft, verification, cache and scheduling costs.

- **Native MTP:** a trained head distributed with Qwen4. No second full language model is required, but the artifact and runtime must retain and support the head.
- **DFlash2:** a separate, target-specific block drafter. The [RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) and [Inco derivative](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) are not arbitrary interchangeable small Qwen models. The runtime needs the correct hidden-state interface and draft implementation.
- **Small independent draft:** supported generically in some engines, but matching a tokenizer is not proof of Qwen4 hybrid-cache, rollback or verification compatibility. Benchmark only a documented model pair.
- **Prompt lookup / n-gram drafting:** can exploit repeated code or text without draft weights. [llama.cpp documents several implementations](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md); Qwen4 compatibility still needs a real test. The model's PLE/n-gram embedding table is a different mechanism, not speculative generation.

With correct exact speculative verification, a weaker draft primarily hurts speed, not the target distribution. This depends on the implementation and sampling mode. Approximate acceptance, synthetic benchmarking modes and different quantizations are not equivalent guarantees. Identical greedy outputs on a small test are a useful check, not proof of all sampled-output behavior. [Splash 1.8.1 documents its rejection-sampling path](https://github.com/incoai/splash/blob/1.8.1/docs/api.md#sampling).

**Do not multiply independent speedup claims.** Native MTP, an external drafter, lower-bit kernels and runtime changes can overlap or replace one another. A high acceptance percentage is not itself a throughput result.

## Which runtime should you test?

| Runtime or API route | Useful role | Compatibility check before use |
| --- | --- | --- |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) / GGUF | Portable Metal baseline and native MTP | Pin build and artifact; confirm actual MTP initialization and supported flags. |
| [oMLX](https://github.com/jundot/omlx) | Mac serving, Qwen4-aware kernels and runtime-specific MTP/DFlash paths | Check selected engine, checkpoint tensors, settings and startup logs. Automatic engine selection can change the experiment. |
| [Splash](https://github.com/incoai/splash) | Specialized Apple kernels and DFlash2 | Verify exact target/draft pair and hardware support; pin version. The cited 1.8.1 setup cannot provide its own no-draft control. |
| [Upstream MLX-LM](https://github.com/ml-explore/mlx-lm/pull/2140) | Python/MLX workflows | On review, Qwen4 official-checkpoint support PR #2140 was open, draft and unmerged. Fork support is not released upstream support. |
| [Specialized Qwen4 MLX kernels](https://github.com/lawrencehui/qwen4-mlx) | Experimental same-machine kernel A/B tests | Distinguish the output-exact profile from the faster profile with changed floating-point reductions; check chip coverage. |
| LM Studio, Ollama and other app/API wrappers | Convenient local access | The app name or OpenAI-compatible API does not establish model, quantization, engine version or speculation support. Inspect the actual backend. |
| [vLLM](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) / [SGLang](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) | GPU serving with Qwen4-specific kernels/MTP | Use the model-specific recipe and appropriate hardware. A Mac cannot inherit NVIDIA benchmark rates by exposing the same API. |

## Ranked experiments for your Mac

### 1. Establish the real baseline

Record the exact M-series chip, GPU cores, unified memory, cooling, macOS, power mode, target repository/revision, quantization, runtime/build, context and reasoning settings. Confirm whether the existing 63 tokens/s already uses MTP or DFlash2. If it does, you cannot count the same uplift again.

### 2. A/B native MTP if your artifact contains it

For a compatible local GGUF and current llama.cpp, an illustrative single-slot server command is:

```bash
llama-server -m /path/to/local-qwen4-q4.gguf \
  --host 127.0.0.1 -ngl all -fa on -c 8192 -np 1 \
  --spec-type draft-mtp --spec-draft-n-max 1
```

Use the first shard when your GGUF is split. Check `--help` and the [current documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md); verify MTP loads in logs. Compare `--spec-type none` with depth 1 on identical inputs, then test depths 2/3 if supported and memory permits. More drafting can be slower. The launch article's +22% used depth 3; that is not a recommendation that depth 3 wins on every Mac.

Some conversions omit the head, and [a compatibility issue reports older builds discarding it](https://github.com/ggml-org/llama.cpp/issues/34117). Loading the model or accepting a flag is insufficient evidence.

### 3. Compare a supported DFlash2 engine on your actual tasks

Use existing local target files where possible. Test code, structured tool output/JSON and prose separately. Record draft revision, accepted tokens per cycle, draft depth and total decode time. Compare the same target and quantization across runtimes; where a no-draft control is unavailable, label the comparison as a whole-engine comparison.

For the cited Splash recipe, see the [version-pinned setup](https://github.com/soratronix/splash-qwen4-draft/tree/eafd9bb4e3a87d7395249c30376ad088c5232cd2). Review software and model terms before installation. Do not copy a 128-GB Max configuration onto an unknown base Mac without checking memory and hardware requirements.

### 4. Change precision only with a quality check

Fewer weight bytes can improve memory-bound decode, but smaller files do not guarantee faster kernels. GGUF Q4_K_M, MLX affine 4-bit, oQ4e mixed precision, FP8 and NVFP4 are not interchangeable artifacts. Different always-active tensors may use different precisions. Re-run held-out quality tests after a quantization change.

Offloading PLE/weights to host memory or SSD can make the model fit; it is not a guaranteed speed optimization. Record actual residency, memory pressure, swap and offload settings. Do not derive a hard impossibility theorem from active-parameter count and headline memory bandwidth: launch overhead, expert reuse and multi-token verification change that arithmetic.

### 5. Optimize response time without mislabeling decode

Shorter prompts and prefix caching can reduce time to first token. Reduced reasoning can shorten the generated response. Neither automatically raises steady-state tokens/s. Keep reasoning settings fixed for throughput comparisons and count all generated reasoning tokens, not just the visible final answer.

Batching is useful for multiple users. Report combined throughput, each stream's rate and latency separately. It cannot satisfy a 200-token/s single-user requirement merely by summing four streams.

## What changes after fine-tuning?

**Training the same architecture is a behavior/quality change, not a promised speed upgrade.** An adapter may help an agent finish in fewer tokens without changing tokens/s. Unmerged LoRA can add runtime work; merging can avoid adapter application overhead but creates a new artifact whose speed and quality must be measured.

There are two distinct speculation hazards:

1. **The export can lose MTP.** [Axolotl's Qwen4 guide](https://docs.axolotl.ai/docs/models/qwen4.html) explicitly says Transformers does not load/train MTP and merged checkpoints omit it. Verify the tensor inventory and runtime log rather than assuming a successful merge preserves the head.
2. **The old drafter may match the adapted target less well.** Keeping the head or separate DFlash2 weights preserves those weights, not their agreement with updated hidden states. Acceptance can go up or down. Retargeting a drafter is a separate training/validation task, not an automatic step or guaranteed net gain.

Keep the original base immutable and adapters separate. Save exact base/tokenizer/trainer revisions, adapter targets, quantization and export metadata. Compare four variants on the **same machine**:

| Target | Plain decode | Supported speculation |
| --- | --- | --- |
| Original base | Baseline speed and quality | Baseline acceptance and speed |
| Adapted target | Adapter overhead / merged speed | Post-training acceptance and speed |

If merging or requantizing, add those exact artifacts as separate variants. Require fresh-process adapter reload and destination-runtime generation tests. PEFT [checkpoint](https://huggingface.co/docs/peft/en/developer_guides/checkpoint) and [merge guidance](https://huggingface.co/docs/peft/en/developer_guides/lora) explain why an adapter is not a standalone model. No result here establishes that ordinary fine-tuning makes 63 become 200 tokens/s.

## A repeatable measurement protocol

- **One active request**, one model in use, fixed sampling/reasoning and no competing GPU workload.
- Use exact tokenizer-counted prompts around **512, 4K and 16K tokens**, where memory allows. Include real code/tool tasks and prose. Retain actual counts, not requested nominal lengths.
- Generate **at least 256 tokens** when the task permits. Record early stops and all actual lengths; never silently remove slow or short cases.
- Warm up once; retain **at least five trials** per configuration. Alternate run order and report every sample, median and range.
- Separate model loading, **prefill tokens/s**, **time to first token**, **decode tokens/s**, and total response time. Count reasoning as output.
- For client timing, use token counts and a monotonic clock. Decode rate after the first token is `(generated_tokens - 1) / (last_token_time - first_token_time)`; streamed chunks may contain several tokens, so distinguish client delivery rate from engine timing.
- Record memory pressure, peak memory, swap change, thermal/power state, cache state, draft acceptance and accepted length. Include an approximately **10-minute active-generation soak**, not only cool-start bursts.
- Pin model/tokenizer/draft revisions and runtime commits. Store sanitized prompts or local hashes, flags, raw timings and correctness outcomes. Do not upload private evaluation fixtures or credentials.

`llama-bench` is useful for plain controlled model timing, but do not assume it exercises the server's speculation path. [llama.cpp SPEED-Bench](https://github.com/ggml-org/llama.cpp/tree/master/tools/server/bench/speed-bench) measures the running server. Pair microbenchmarks with real requests and quality checks.

## Instructions for another agent

> Assess Qwen4-35B-A3B on this machine. First inventory hardware, model/draft/tokenizer revisions, quantization and runtime settings without changing them. Determine whether the existing rate already uses speculation. Keep prompts/results local. Do not install, download large artifacts, trust remote code, upload data, provision paid compute or change power settings without authorization. Benchmark batch/concurrency 1 using the protocol above. Compare plain decoding with the pinned runtime's supported native MTP and, only if compatible, DFlash2. Preserve every run and correctness result. If this is a fine-tuned target, verify adapter/base matching, export tensor inventory and reload, then run the four-way base/adapted × plain/speculative comparison. Label unsupported cases and stop rather than inventing compatibility. Never report prefill, an aggregate batch total or a short peak as sustained single-stream decode.

## Choose the route that fits the requirement

| Requirement | Practical choice |
| --- | --- |
| Keep the current base Mac and Qwen4 | Measure first; test supported MTP/DFlash2 and exact quantization. The base-M4 report is evidence for roughly 63 in one setup, not a ceiling or a 200 promise. |
| Require 200 on one local Apple stream | Max-class hardware plus specialized speculation has qualifying public reports. Reproduce your workload before purchasing; short-task medians do not establish long-run performance. |
| Require 200 on one stream regardless of location | Published H200/B300 Qwen4 serving results qualify. Get a current cost quote, approve data handling and benchmark before committing to a service. |
| Require 200 total across users | Benchmark concurrency and queueing separately; include per-user decode and TTFT. |
| Keep hardware fixed but improve task completion | Consider fewer reasoning/tool tokens, prompt reuse or a smaller model—with separate quality evaluation. A smaller model is a changed capability requirement, not a free acceleration of Qwen4. |

## Sources and limits

Primary model references: [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B), [tokenizer notes](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md), [HF launch article](https://huggingface.co/blog/qwen4), and [Qwen repository](https://github.com/QwenLM/Qwen4). Runtime and benchmark sources are linked alongside their claims. The [M5 Max raw speed records](https://github.com/soratronix/splash-qwen4-draft/blob/eafd9bb4e3a87d7395249c30376ad088c5232cd2/speed-results-2026-12-14.txt) support the task medians; the pinned repository documents their limitations.

This is a source review as of December 20, 2026, not an exhaustive benchmark lab. Provider/maintainer results, community uploads, personal measurements and calculated illustrations are distinct evidence classes. Recheck evolving support and terms. The exact base Mac, artifact and measurement behind 63 tokens/s are still needed for a personalized estimate.
