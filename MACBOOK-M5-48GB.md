# Run Qwen 35B on a 48 GB M5 MacBook Pro

**Start with Qwen3.6-35B-A3B in 4-bit MLX.** It uses about 20.4 GB of weight files. At a 4,096-token prompt, 48 GB community runs generated about [100 tokens/s on M5 Pro with 16 GPU cores](https://omlx.ai/benchmarks/performance/wlhefn49), [107 on Pro with 20](https://omlx.ai/benchmarks/performance/wncx59cx) and [157 on Max with 40](https://omlx.ai/benchmarks/performance/7qtihg3v). Those are oMLX results. The included MLX LM script measures what your Mac actually delivers.

Reviewed December 13, 2026 · [Read on the web](https://sandeshbagmare.github.io/low-memory-llm-guide/macbook-m5-48gb.html) · [Repository](https://github.com/sandeshbagmare/low-memory-llm-guide) · [Inference fundamentals](https://sandeshbagmare.github.io/low-memory-llm-guide/)

Use [the agent instructions](#instructions-for-an-agent) for a repeatable terminal setup, [oMLX](#run-in-omlx) for a graphical interface, or [the comparison](#which-model-should-i-run) to choose a model. If you mean **Qwen3.5-35B-A3B** specifically, use `--model 3.5` throughout. The newer Qwen4 needs its own setup; see the [Qwen4 speed assessment](qwen4-speed.html) for MTP, DFlash2 and the 200 tokens/s target.

## Instructions for an agent

Give an agent this file or its GitHub URL and the following assignment.

> On my 48 GB M5 MacBook Pro, install and benchmark one local Qwen 35B model using this guide. Default to Qwen3.6-35B-A3B-4bit. Respect any exact model I specify. Use the pinned script, check the machine, verify correctness, compare settings, and keep the quickest reliable preset for my workload. Test the local API and report actual results with the revision, commands, peak memory and swap change. Use only local inference. Leave the server running on loopback if I requested an active endpoint. Otherwise stop the instance you started. Do not upload prompts or benchmarks, change macOS memory limits, close my apps, or install additional large models without my approval. If you cannot access the Mac, report that and give me the commands. Never substitute published results for my measurements.

### 1. Identify the machine

Run this in a native macOS Terminal. The filtered output avoids collecting a serial number.

```bash
uname -m
sw_vers -productVersion
system_profiler SPHardwareDataType SPDisplaysDataType |
  grep -E 'Chip:|Chipset Model:|Total Number of Cores:|Memory:'
sysctl -n hw.memsize
sysctl vm.swapusage
df -h "$HOME"
```

Expect `arm64`. Read the GPU core count under Graphics/Displays. The hardware section also lists CPU cores. [Apple’s specifications](https://www.apple.com/macbook-pro/specs/) list these 48 GB configurations.

| Chip | GPU cores | Memory bandwidth |
| --- | ---: | ---: |
| M5 Pro | 16 or 20 | 307 GB/s |
| M5 Max | 40 | 614 GB/s |

The 32-core M5 Max is a 36 GB configuration. If memory or chip differs, use the benchmark procedure and treat the estimates below as reference points. The integrated GPU shares memory with macOS and apps. No separate GPU is required.

### 2. Prepare one environment

Use native Python 3.11–3.13 and Git. If missing, install the [macOS Python 3.12 package](https://www.python.org/downloads/macos/) and use `xcode-select --install` for Git. With Homebrew already installed, `brew install python@3.12` is another option. Keep at least 26 GB free on the model cache volume for a fresh download, plus space for your normal work. Plug in power, record the power mode, and unload any other local model you control.

```bash
git clone https://github.com/sandeshbagmare/low-memory-llm-guide.git
cd low-memory-llm-guide
git rev-parse HEAD
bash scripts/qwen-mac.sh check
```

If already in this repository, start at `git rev-parse HEAD`. Review [the launcher](https://github.com/sandeshbagmare/low-memory-llm-guide/blob/main/scripts/qwen-mac.sh) and [Python code](https://github.com/sandeshbagmare/low-memory-llm-guide/blob/main/scripts/qwen_mac.py) before running them. The launcher creates a private virtual environment under `~/Library/Application Support/low-memory-llm-guide` and installs [MLX LM 0.32.2](https://pypi.org/project/mlx-lm/0.32.2/). The check prints the machine and software versions without downloading weights.

### 3. Tune once and ask a question

Run from the repository root. Choose **one** model. The first tune downloads about 20.4 GB from Hugging Face. Network access is needed for packages and weights. The text prompts run locally.

```bash
bash scripts/qwen-mac.sh tune --model 3.6 --tokens 4096 --trials 3
bash scripts/qwen-mac.sh ask --model 3.6 --max-tokens 256 \
  --prompt 'Write a Python function that deduplicates strings in order. Include two tests.'
```

For the original Qwen3.5, use this pair instead.

```bash
bash scripts/qwen-mac.sh tune --model 3.5 --tokens 4096 --trials 3
bash scripts/qwen-mac.sh ask --model 3.5 --prompt 'Explain the cost of a Python set lookup.'
```

The two checkpoints are [Qwen3.6 at 38740b8](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit/tree/38740b847e4cb78f352aba30aa41c76e08e6eb46) and [Qwen3.5 at 1e20fd8](https://huggingface.co/mlx-community/Qwen3.5-35B-A3B-4bit/tree/1e20fd8d42056f870933bf98ca6211024744f7ec). The script pins their full revisions, reuses the Hugging Face cache and disables remote model code. Each model has a separate preset.

- **Correctness.** The model must answer a simple arithmetic question with `42`. The timing prompt contains repeated Python code followed by a counting instruction. Each timed trial must reach 128 tokens and begin with the first ten integers in order. These are smoke tests. Use the work sample below for quality.
- **Timing.** The script loads once, warms each prefill chunk size and rotates through 512, 1,024 and 2,048 tokens. Each timed request has a fresh cache, a fixed prompt length, one stream, greedy decoding and thinking disabled. The winner has the lowest median elapsed generation request time among settings that pass every timed trial. This excludes the download and model load.
- **Reading the result.** `ttft_s` measures time to the first emitted token, `prompt_tps` is MLX's input rate and `decode_tps` counts intervals after the first token. `peak_gb` is the MLX allocation peak after resetting the counter for each request. Use Activity Monitor for overall pressure and swap. Do not interpret the peak as total Mac memory or a minimum RAM requirement.
- **Persistence.** Open `~/Library/Application Support/low-memory-llm-guide/qwen-3.6.json` for every trial, median, range and selected step. A successful tune replaces that model's preset. Failed trials cannot overwrite it with an invalid winner. The script reuses a matching machine and runtime preset for `ask` and `serve`, with 1,024 as fallback. `--step 512` overrides it. The setting changes prefill chunking. It does not set the context window.

For greater confidence run `tune --tokens 8192 --trials 6` with the same model flag if you routinely paste large code excerpts. Try `--tokens 1024` for short chats. This compares 512 with 1,024 because larger chunks perform the same work on this input. Archive each JSON file before retuning. If the top two timings overlap, compare six trials on real tasks and favor the lower-memory setting when speed is indistinguishable.

### 4. Keep the model loaded

For repeated requests start a local server. Calling `ask` for every turn reloads the model each time.

```bash
bash scripts/qwen-mac.sh serve --model 3.6 --port 8080 --max-tokens 1024
```

In another Terminal, wait for the first request to finish. A local client can use base URL `http://127.0.0.1:8080/v1` and model `default_model`. Use the selected server's default alias to reuse the pinned local snapshot.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"default_model","messages":[{"role":"user","content":"Compute 17 + 25. Reply with the number alone."}],"temperature":0,"max_tokens":64,"stream":false,"chat_template_kwargs":{"enable_thinking":false}}'
```

Verify that `choices[0].message.content` contains `42` and inspect `usage`. A successful HTTP response alone is insufficient. If port 8080 is taken, pick another high port and update both commands. This [development server](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/server.py) is for a trusted local user. Keep it on loopback, avoid public tunnels and stop it with Control-C before loading a different model. The script limits prompt and decode concurrency to one and retains up to two prompt caches. Clients can override the output budget, so set limits there too.

### 5. Validate the work, then report

Test three representative requests with a fresh conversation for each. Use the same examples for all configurations. Record time to a **correct** result, including retries, generated reasoning and tool calls.

1. Ask for a function that keeps the first occurrence of each item without changing order. Check `["b","a","b"] → ["b","a"]`, empty input and repeated empty strings. Inspect generated code before running it.
2. Provide a short document containing two conflicting deadlines, one marked superseded. Ask for the active date and an exact supporting sentence. Check both against the source.
3. Ask for a JSON object containing only `name` and `count`. Parse it, verify types and reject added prose. For an agent that calls tools, add a harmless mock tool and check its name and arguments before considering live use.

If any answer fails, test with thinking enabled and a larger output allowance. Keep that result separate from the fast preset.

```bash
bash scripts/qwen-mac.sh ask --model 3.6 --think --max-tokens 4096 \
  --prompt 'Find a counterexample to sorting a list before removing duplicates when first occurrence order matters.'
```

Return the following information to the owner, replacing every placeholder with evidence. Label missing measurements explicitly.

```text
Mac chip / GPU cores / RAM / macOS / power mode
Repository commit / model ID and revision / runtime and MLX versions
Cold download and load time / prompt length / output length / trial count
Selected prefill step / median first-token seconds / prompt tokens per second
Median decode tokens per second and range / median total seconds
MLX peak GB / memory pressure / swap before and after
Arithmetic and API checks / real tasks passed / retries / limitations
Preset path / exact rerun command / endpoint and whether still running
```

## Which model should I run?

Use the links in the first column to check the exact MLX downloads. Sizes sum the `.safetensors` files in decimal GB. Allow additional space for tokenizer files, caches and temporary buffers.

| Model and weights | Best use | Main tradeoff |
| --- | --- | --- |
| [Qwen3.6-35B-A3B, 20.40 GB](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit/tree/38740b847e4cb78f352aba30aa41c76e08e6eb46) | Default for interactive coding, chat and tool use | Room for an editor and browser depends on context and other apps |
| [Qwen3.5-35B-A3B, 20.39 GB](https://huggingface.co/mlx-community/Qwen3.5-35B-A3B-4bit/tree/1e20fd8d42056f870933bf98ca6211024744f7ec) | Reproduce an existing 3.5 workflow | Lower reported competitive coding score than 3.6 |
| [Qwen3.8-27B, 16.05 GB](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit/tree/main) | Difficult algorithms and science questions | Dense computation makes long answers slow |
| [Qwen4-35B-A3B, 32.15 GB](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/main) | Repository-scale software tasks when memory is available | Least headroom here. Start with a short prompt and one model |
| [Gemma 4 26B A4B IT, 15.34 GB](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit/tree/main) | A second model family to test on everyday prompts | Different template and tool behavior. Retest your integration |
| [Qwen3.5-9B, 5.95 GB](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit/tree/main) | Summaries and extraction while running memory-heavy apps | Less capable on difficult coding tasks |

### How capable are they?

These are developer-reported scores for the original models. GPQA Diamond tests difficult science questions. LiveCodeBench v6 tests competitive programming. Neither measures the chance of solving a particular bug. Scores depend on reasoning budgets, tools and evaluation settings. Quantization and short local output caps can change results.

| Model card | GPQA Diamond | LiveCodeBench v6 |
| --- | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B#benchmark-results) | 89.2 | 90.3 |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-27B#benchmark-results) | 86.0 | 80.4 |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B#benchmark-results) | 84.2 | 74.6 |
| [Gemma 4 26B A4B](https://gemma.ai/models/gemma-4/model-card/) | 82.3 | 77.1 |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B#benchmark-results) | 81.7 | 65.6 |

For software agents, [Qwen4’s own comparison](https://qianwen-res.oss-cn-beijing.aliyuncs.com/qwen4-35ba3b/score.png) reports **61.8 for Qwen4-35B-A3B and 42.2 for Qwen3.8-27B on DeepSWE v1.1**. The same chart gives Qwen3.8 the edge on GPQA, 89.2 to 86.9. I would try Qwen4 for extended repository tasks and Qwen3.8 for hard standalone questions. Qwen3.6 remains my first download for a fast all-purpose assistant because it leaves more memory free than Qwen4.

## Measured speed on 48 GB Macs

Each linked number is **generated tokens per second** in a separate [oMLX community submission](https://omlx.ai/benchmarks/performance) with a 4,096-token prompt and a 4-bit model. The headings count GPU cores. These examples show achievable performance. They are neither a representative average nor a promised minimum.

| Model | Pro 16 | Pro 20 | Max 40 |
| --- | ---: | ---: | ---: |
| Qwen3.6 35B | [100.3](https://omlx.ai/benchmarks/performance/wlhefn49) | [106.7](https://omlx.ai/benchmarks/performance/wncx59cx) | [156.9](https://omlx.ai/benchmarks/performance/7qtihg3v) |
| Qwen3.5 35B | [98.6¹](https://omlx.ai/benchmarks/performance/2lecpa1l) | [84.9](https://omlx.ai/benchmarks/performance/cl1tffqe)–[98.4](https://omlx.ai/benchmarks/performance/223fpemo) | [133.2²](https://omlx.ai/benchmarks/performance/vce37ebl) |
| Qwen3.8 27B | [17.4](https://omlx.ai/benchmarks/performance/4atpth6k) | [17.9](https://omlx.ai/benchmarks/performance/cn2ipgct) | [32.9](https://omlx.ai/benchmarks/performance/evx1tgiw) |
| Qwen4 35B | [99.5](https://omlx.ai/benchmarks/performance/cklspmhi) | [102.1](https://omlx.ai/benchmarks/performance/wm6fbg2k) | [143.0](https://omlx.ai/benchmarks/performance/vbxzrjsa) |
| Gemma 4 26B | [67.0](https://omlx.ai/benchmarks/performance/kcplc7im) | [70.0](https://omlx.ai/benchmarks/performance/p1quumfh) | [106.9](https://omlx.ai/benchmarks/performance/dd40bzuh) |
| Qwen3.5 9B | [56.0](https://omlx.ai/benchmarks/performance/cgkpfwtd) | [55.9](https://omlx.ai/benchmarks/performance/ojnjxaie) | [98.9](https://omlx.ai/benchmarks/performance/thicm3b2) |

¹ The Qwen3.5 Pro 16 run enabled Apple Neural Engine prefill. ² This older Max submission lacks detailed acceleration settings. Other uploads use differing macOS and oMLX versions, prompt content and sometimes conversion labels. Some Qwen4 runs use release candidates. The logs list chip and RAM but do not establish the Mac chassis, cooling or checkpoint hash. I did not reproduce them on a Mac.

### How long will a response take?

For Qwen3.6-35B-A3B these three runs had DFlash, MTP, SpecPrefill and TurboQuant disabled. Input speed measures how quickly the model reads. Output speed measures how quickly it writes.

| Run | Prompt tok/s | First token | Peak reported | Estimated 512-token response |
| --- | ---: | ---: | ---: | ---: |
| [Pro 16, oMLX 0.8.2](https://omlx.ai/benchmarks/performance/wlhefn49) | 2,878 | 1.423 s | 20.0 GB | 6.5 s |
| [Pro 20, oMLX 0.8.5](https://omlx.ai/benchmarks/performance/wncx59cx) | 2,047 | 2.001 s | 20.0 GB | 6.8 s |
| [Max 40, oMLX 0.8.2](https://omlx.ai/benchmarks/performance/7qtihg3v) | 2,867 | 1.429 s | 20.0 GB | 4.7 s |

The last column is **calculated** as first-token seconds + 511 ÷ decode rate, assuming a warm model and constant speed. The Pro 16 run used mixed code and the others used Python. This illustrates why a faster decode result can still finish later. Loading, hidden thinking, long context, tools and queueing add time. For instance, 2,000 extra reasoning tokens at 100 tokens/s add about 20 seconds before the final answer.

## Run in oMLX

This is the closest route to the published measurements. Choose it instead of the script if you want a desktop interface. Downloading both ways may store duplicate weights.

1. Install the Apple silicon DMG for your macOS version from [oMLX releases](https://github.com/jundot/omlx/releases). The [0.8.5 release](https://github.com/jundot/omlx/releases/tag/v0.8.5) is a reference for these steps. Move the app to Applications.
2. Launch the app, select a model directory and start the local server. In [Admin](http://localhost:8000/admin) open **Downloader → Hugging Face → Repository ID**. Choose MLX and download **one** full checkpoint from the list below.
3. Click the status badge to load it. Open [Chat](http://localhost:8000/admin/chat), select the model and send the arithmetic check. Keep remote code disabled for these conversions. If your version asks to run model code, verify the exact ID and update the app before continuing.
4. Start with a fresh chat, a 4,096-token prompt or smaller, an 8,192-token window if configurable, one request and 512 output tokens. Turn off optional accelerators for the first test. Unload the model before trying the next. See the [app quick start](https://github.com/jundot/omlx/tree/v0.8.5#quick-start).

| Choice | Paste this repository ID |
| --- | --- |
| Default | `mlx-community/Qwen3.6-35B-A3B-4bit` |
| Original 35B | `mlx-community/Qwen3.5-35B-A3B-4bit` |
| Dense reasoning | `mlx-community/Qwen3.8-27B-4bit` |
| Software agent | `mlx-community/Qwen4-35B-A3B-4bit` |
| Alternative family | `mlx-community/gemma-4-26b-a4b-it-4bit` |
| Smallest here | `mlx-community/Qwen3.5-9B-4bit` |

The [Qwen4 conversion notes](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/blob/8f55c0174eea7d6ee46ccaefdc1b59b219800209/README.md) specify a standard tokenizer, text and image support, no video and no MTP head. Its [architecture](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview) includes a further 20B n-gram embedding beyond the named 35B. That helps explain the larger download. The included MLX LM launcher targets only Qwen3.5 and Qwen3.6 35B.

## Why Qwen 35B runs quickly

[Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B#model-overview) is a mixture of experts. The 35B describes total language parameters. About 3B participate for each token. Each expert layer routes the token to eight of 256 experts and also uses a shared expert. Different tokens can select different experts, so keep the whole model available. This explains how the sparse 35B can stream faster than a dense 9B while occupying much more memory.

**Weight traffic.** Decode processes one new token per stream at each ordinary step. Four-bit packing cuts the weight bytes that the GPU needs to read. Quantization scales, routing, active embeddings, unpacking, memory reuse and kernel efficiency all affect the real rate. Dividing bandwidth by the full sparse checkpoint size gives a misleading prediction. A model's nominal bit width also omits tensors stored at higher precision.

**Attention state.** Ten of the 40 layers use full attention. The other 30 use Gated DeltaNet with recurrent state. MLX LM creates [different cache objects for those layers](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/qwen3_5.py#L347-L348). For one sequence with two KV heads of width 256 and two bytes per value, the full-attention portion is `2 × 10 × 2 × 256 × 2 = 20,480 bytes/token`. That is 80 MiB at 4,096 tokens and 640 MiB at 32,768. Add recurrent state, allocation rounding, activations, temporary workspaces, weights, other cached conversations and the operating system. These figures describe only the conventional key/value tensors.

**Prompt processing.** The GPU can process many known prompt positions together. Larger prefill chunks can improve utilization and require more temporary memory. Smaller chunks can avoid pressure. Choose using the measured first-token delay and total request time. Reusing an exact prompt prefix can help repeated work. Keep common instructions and tool definitions stable at the beginning and put changing content at the end. Check `usage.prompt_tokens_details.cached_tokens` when present. Hybrid caches can restrict which prefixes the [server can reuse](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/server.py#L838-L864).

**Reasoning budget.** Both pinned templates default to thinking. The script sets `enable_thinking=false` for direct answers using the [template's supported switch](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit/blob/38740b847e4cb78f352aba30aa41c76e08e6eb46/chat_template.jinja). This can reduce the number of generated tokens without raising the hardware's token rate. Use `--think` for harder problems. Inspect the answer and finish reason before lowering output limits.

## Test multi-token prediction

For longer coding completions try this optional **oMLX** experiment after measuring the default. It needs a different checkpoint. A draft head proposes extra tokens, then the main model checks them. Accepted tokens can save serial passes. When proposals are rejected often, verification, memory traffic and extra work can cancel the benefit. See the [draft model walkthrough](https://sandeshbagmare.github.io/low-memory-llm-guide/#draft).

1. Stop the MLX LM server and unload the baseline model. Download [Jundot/Qwen3.6-35B-A3B-oQ4e-mtp](https://huggingface.co/Jundot/Qwen3.6-35B-A3B-oQ4e-mtp/tree/1238597fa6806fa0d9e957d716104fea8b5808c9) in oMLX. Budget about **22.13 GB** for this additional mixed-precision checkpoint. Its weights include an MTP head.
2. In Model Settings start with Lightning MTP off. Disable DFlash, SpecPrefill, TurboQuant, expert offload and VLM MTP. Run the built-in performance benchmark with a Python code prompt, 4,096 input tokens, 128 generated tokens and one stream. Keep results private. Log first token, generation speed and memory.
3. Enable **Lightning MTP**, keeping the same checkpoint. On Pro try adaptive maximum depth 3 if the control is available. On Max start with the default. Review the settings in the linked runs. The **Copy Recipe** and **Apply custom recipe** controls can transfer settings across compatible versions. Check context and cache limits after importing a recipe.
4. Warm up both settings. Alternate their order and take at least three measurements each. Repeat using a normal code edit and one writing prompt. Keep MTP only if it improves median time to a correct result without sustained swap growth. To revert, turn it off or unload the extra checkpoint and select the original MLX model.

| oMLX 0.8.5 run | Prompt tok/s | Decode tok/s | First token | Peak reported |
| --- | ---: | ---: | ---: | ---: |
| [Pro 20, MTP off](https://omlx.ai/benchmarks/performance/jswa9b90) | 3,308 | 78.7 | 1.238 s | 21.2 GB |
| [Pro 20, MTP on](https://omlx.ai/benchmarks/performance/oc8k91n3) | 3,283 | 109.1 | 1.248 s | 22.5 GB |
| [Max 40, MTP on](https://omlx.ai/benchmarks/performance/8rvs1e7s) | 6,558 | 160.6 | 0.625 s | 22.5 GB |

The two Pro uploads differ by **39% in decode speed** while first-token delay is nearly unchanged. The 109.1 result is close to the ordinary 4-bit Pro example of 106.7 above. The 39% comparison applies only to the two mixed-precision runs. There is no corresponding Max control here. These logs omit the checkpoint revision. The linked revision is a reproducible download choice.

The [oMLX 0.8.5 benchmark loop](https://github.com/jundot/omlx/blob/318f6c65e1ba74772233e67b0c0e1b094f5ba96c/omlx/admin/benchmark.py#L1056-L1066) uses greedy generation, ignores early EOS and skips cache storage. Its [default is 128 output tokens](https://github.com/jundot/omlx/blob/318f6c65e1ba74772233e67b0c0e1b094f5ba96c/omlx/admin/benchmark.py#L51-L55) and [custom lengths are excluded from upload](https://github.com/jundot/omlx/blob/318f6c65e1ba74772233e67b0c0e1b094f5ba96c/omlx/admin/benchmark.py#L2609-L2623). That is why the sampler preferences on a model page may differ from the test. The script uses its own fixed code prompt and honors EOS. Compare settings within each runtime first.

## Fix slow or failed runs

| Symptom | First action |
| --- | --- |
| `x86_64` or an incompatible wheel | Turn off Rosetta for Terminal and use a native Python. Recheck `uname -m` and `python3.12 -c 'import platform; print(platform.machine())'`. |
| Download stops | Check free space on the Hugging Face cache volume and rerun the same command. Keep the revision unchanged. |
| Long delay before the answer | Separate cold loading from prefill. Use `serve` for repeated work. Shorten the input, then retest chunk sizes. |
| Fast token rate but slow task | Count reasoning tokens, retries and tool calls. Ask for a shorter answer or disable thinking for simple tasks. |
| Memory pressure turns yellow or red, or swap keeps growing | Stop the run. Unload duplicate models. Try `ask --step 512` with a short prompt, one stream, or the 9B model. Do not raise system memory limits. |
| Preset rejected or incomplete answer | Check the revision, template and output cap. Run `ask` with the failing instruction. Inspect any early stop or extra formatting before retesting. |
| Chat works but API fails | Verify the port, loopback URL and `default_model` alias. Use the chat completions endpoint and read the server log. |
| Fast first run, slow later runs | Compare power mode, fans, background applications, swap and input length. Repeat after a few minutes under the intended load. |

For implementation details, inspect the pinned [MLX loader](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/utils.py#L648-L708), [MoE weight mapping](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/qwen3_5_moe.py#L21-L52), [tokenizer](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tokenizer_utils.py#L391-L406) and [streaming timing code](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/generate.py#L665-L771). The launcher and presets were checked against source and simulated responses. Native execution and speed still need verification on your Mac.
