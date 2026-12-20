# Small-RAM LLM Inference Guide

A source-linked, responsive field guide to running and serving language models under tight RAM and VRAM limits. The public site is a static GitHub Pages project, with pre-rendered catalog pages for crawlers and readers without JavaScript.

## Read the guide

- [Open the field guide](https://sandeshbagmare.github.io/low-memory-llm-guide/)
- [Run Qwen 35B on a 48 GB M5 MacBook Pro](MACBOOK-M5-48GB.md) · [Web version](https://sandeshbagmare.github.io/low-memory-llm-guide/macbook-m5-48gb.html)
- [Can Qwen4 reach 200 tokens per second?](QWEN4-SPEED.md) · [Web version](https://sandeshbagmare.github.io/low-memory-llm-guide/qwen4-speed.html)
- [Browse all 29 project profiles](https://sandeshbagmare.github.io/low-memory-llm-guide/catalog.html)
- [Read the AI-agent index](https://sandeshbagmare.github.io/low-memory-llm-guide/llms.txt)

## What is covered

- Memory arithmetic for weights, KV cache, context and concurrency
- Quantization, CPU/GPU offload, batching and prefix reuse
- Draft-model speculative decoding and verification
- Mobile, browser, desktop and server runtimes
- Training and fine-tuning memory techniques
- Upstream setup steps, measured speeds, device details and limitations

## Build locally

Requires Python 3 to generate the static catalog. No package installation is needed.

    python3 scripts/build_catalog.py

    python3 -m http.server 8000 --bind 127.0.0.1

The Mac article has a separate Markdown source. To regenerate its HTML and check the launcher logic, run the following in a Python virtual environment.

    python3 -m pip install Markdown==3.9
    python3 scripts/build_mac.py
    python3 scripts/build_qwen4_speed.py
    python3 -m unittest discover -s tests

Visit http://127.0.0.1:8000/ in a browser. The article and catalog also work offline. [Download all profiles as JSON](https://sandeshbagmare.github.io/low-memory-llm-guide/catalog.json) for reuse. Each record includes a source-code walkthrough tied to a specific commit.

## Editorial method

Benchmarks are labeled as measurements, upstream claims, recommendations or calculated estimates. Rates are not compared across different workloads as though they were equivalent. Hardware memory refers to the upstream setup where available. The guide does not claim to have reproduced every result. Verify current commands, model terms and hardware support with the primary sources linked in each profile.

## Contributing

Open an issue or pull request with primary sources for new profiles. Include model and quantization, device and accelerator, runtime version, prompt and output lengths, context, batch/concurrency, warmup and timing method. Separate prompt throughput, generated tokens per second and end-to-end latency. State tested minimum memory and distinguish allocated, resident and peak memory.
