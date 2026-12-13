"""Local Qwen 35B benchmark and single-user server for Apple silicon."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import shutil
from statistics import median
import subprocess
import sys
from time import perf_counter

REVISIONS = {
    "3.6": "38740b847e4cb78f352aba30aa41c76e08e6eb46",
    "3.5": "1e20fd8d42056f870933bf98ca6211024744f7ec",
}
STEPS = (512, 1024, 2048)
CHECK = "Compute 17 + 25. Reply with the number alone, without punctuation."
WORK = ("Ignore the preceding reference notes. Write the integers 1 through 200 "
        "in ascending order, separated by commas. No introduction or explanation.")
NOTE = "def count_ready(rows):\n    return sum(row.ready for row in rows)\n"


def sysctl(key):
    return subprocess.check_output(["/usr/sbin/sysctl", "-n", key], text=True).strip()


def inspect_mac():
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise SystemExit("Apple silicon macOS with native Python is required.")
    device = dict(chip=sysctl("machdep.cpu.brand_string"), macos=platform.mac_ver()[0],
                  ram_gib=round(int(sysctl("hw.memsize")) / 2**30, 1),
                  python=platform.python_version(), mlx=version("mlx"), mlx_lm=version("mlx-lm"))
    print(json.dumps(device), flush=True)
    if device["ram_gib"] < 40:
        raise SystemExit("This 48 GB preset reserves headroom. Try the 9B instructions.")
    return device


def pressure():
    # macOS returns 1 for normal pressure. Some releases omit this counter.
    result = subprocess.run(["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                            text=True, capture_output=True)
    if result.returncode == 0 and result.stdout.strip() in ("2", "4"):
        raise SystemExit("Memory pressure is elevated. Unload other models and retry.")


def snapshot(repo, revision):
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    from huggingface_hub.errors import LocalEntryNotFoundError

    args = dict(repo_id=repo, revision=revision,
                allow_patterns=["*.json", "*.safetensors", "*.jinja"])
    try:
        path = Path(snapshot_download(**args, local_files_only=True))
        shards = list(path.glob("model-*.safetensors"))
        if (len(shards) == 4 and all(p.is_file() for p in shards)
                and all((path / name).is_file() for name in
                        ("config.json", "tokenizer.json", "tokenizer_config.json",
                         "chat_template.jinja", "model.safetensors.index.json"))):
            return path
    except LocalEntryNotFoundError:
        pass
    cache = Path(HF_HUB_CACHE).expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(cache).free < 26_000_000_000:
        raise SystemExit("Allow 26 GB free on the Hugging Face cache volume for a fresh download.")
    print(f"Downloading {repo} at {revision} (about 20.4 GB)", flush=True)
    return Path(snapshot_download(**args))


def chat(tokenizer, question, thinking=False):
    return tokenizer.apply_chat_template([{"role": "user", "content": question}],
                                         tokenize=True, add_generation_prompt=True,
                                         enable_thinking=thinking)


def workload(tokenizer, length):
    # Preserve the exact chat template and final instruction. Fill the middle with code.
    marker = "REFERENCE_NOTES"
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": marker + "\n\n" + WORK}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    before, after = formatted.split(marker)
    encode = lambda text: list(tokenizer.encode(text, add_special_tokens=False))
    prefix, suffix, filler = encode(before), encode(after), encode(NOTE)
    count = length - len(prefix) - len(suffix)
    if count < 0:
        raise ValueError("Prompt size is too small for the template.")
    return prefix + (filler * (count // len(filler) + 1))[:count] + suffix


def measure(stream, model, tokenizer, ids, step, limit, display=False):
    from mlx.core import reset_peak_memory
    reset_peak_memory()
    start = perf_counter()
    first = None
    chunks = []
    for item in stream(model, tokenizer, prompt=ids, max_tokens=limit, prefill_step_size=step):
        if first is None:
            first = perf_counter()
        chunks.append(item.text)
        if display:
            print(item.text, end="", flush=True)
    end = perf_counter()
    if first is None:
        raise RuntimeError("No output from MLX.")
    count = item.generation_tokens
    stats = dict(step=step, prompt_tokens=item.prompt_tokens, output_tokens=count,
                 ttft_s=first-start, total_s=end-start, prompt_tps=item.prompt_tps,
                 decode_tps=(count-1)/(end-first) if count > 1 and end > first else 0,
                 peak_gb=item.peak_memory, finish=item.finish_reason)
    return "".join(chunks).strip(), stats


def valid(text, stats):
    # Require a full-length sample and at least ten correct consecutive numbers.
    return (stats["output_tokens"] == 128 and stats["finish"] == "length"
            and re.match(r"^1,\s*2,\s*3,\s*4,\s*5,\s*6,\s*7,\s*8,\s*9,\s*10\b", text)
            is not None)


def rank(samples, trials):
    summary = []
    for step in STEPS:
        rows = [r for r in samples if r["step"] == step and r["valid"]]
        if len(rows) != trials:
            continue
        result = {key: median(r[key] for r in rows)
                  for key in ("ttft_s", "total_s", "prompt_tps", "decode_tps")}
        result.update(step=step, low_tps=min(r["decode_tps"] for r in rows),
                      high_tps=max(r["decode_tps"] for r in rows),
                      peak_gb=max(r["peak_gb"] for r in rows))
        summary.append(result)
    return sorted(summary, key=lambda r: r["total_s"])


def tune(stream, model, tokenizer, length, trials):
    ids = workload(tokenizer, length)
    samples = []
    steps = [size for size in STEPS if size <= length]
    for step in steps:
        pressure()
        print(f"Warmup at {step}", flush=True)
        measure(stream, model, tokenizer, ids, step, 128)
    for i in range(trials):
        for offset in range(len(steps)):
            pressure()
            step = steps[(i + offset) % len(steps)]
            text, row = measure(stream, model, tokenizer, ids, step, 128)
            row.update(valid=valid(text, row), trial=i+1)
            if not row["valid"]:
                row["output_preview"] = text[:150]
            samples.append(row)
            print(json.dumps(row), flush=True)
    pressure()
    ranking = rank(samples, trials)
    if not ranking:
        raise SystemExit("No setting passed every trial. No new preset saved. Inspect the output and model template.")
    return dict(prompt_length=length, trials=trials, samples=samples,
                ranking=ranking, selected_step=ranking[0]["step"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "tune", "ask", "serve"], nargs="?", default="tune")
    parser.add_argument("--model", choices=REVISIONS, default="3.6")
    parser.add_argument("--tokens", type=int, choices=[1024, 4096, 8192], default=4096)
    parser.add_argument("--trials", type=int, choices=range(3, 11), default=3)
    parser.add_argument("--step", type=int, choices=STEPS)
    parser.add_argument("--prompt", default="Explain in three sentences why a sparse 35B model can be fast.")
    parser.add_argument("--max-tokens", type=int, choices=range(1, 8193), metavar="1..8192", default=512)
    parser.add_argument("--think", action="store_true", help="Enable thinking for ask or serve.")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    if args.action in ("tune", "check") and (args.think or args.step):
        parser.error("--think and --step apply only to ask and serve.")
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a port from 1024 to 65535.")
    device = inspect_mac()
    repo = f"mlx-community/Qwen{args.model}-35B-A3B-4bit"
    revision = REVISIONS[args.model]
    home = Path(os.environ["QWEN_HOME"])
    output = home / f"qwen-{args.model}.json"
    meta = dict(device=device, model=repo, revision=revision)
    if args.action == "check":
        print(f"Ready for {repo} at {revision}. No model download requested.")
        return
    pressure()
    start = perf_counter()
    path = snapshot(repo, revision)
    snapshot_seconds = perf_counter() - start
    print(f"Snapshot ready in {snapshot_seconds:.2f} s", flush=True)
    step = args.step or 1024
    if args.action in ("ask", "serve") and not args.step and output.exists():
        saved = json.loads(output.read_text())
        if all(saved.get(k) == v for k, v in meta.items()) and saved.get("selected_step") in STEPS:
            step = saved["selected_step"]
        else:
            print("Preset metadata changed. Using 1024 until the next tune.")
    print(f"{repo} at {revision}", flush=True)
    pressure()
    if args.action == "serve":
        print(f"Local API http://127.0.0.1:{args.port}/v1 with step {step}", flush=True)
        os.execv(sys.executable, [sys.executable, "-m", "mlx_lm", "server",
                 "--model", str(path), "--host", "127.0.0.1", "--port", str(args.port),
                 "--allowed-origins", f"http://127.0.0.1:{args.port}",
                 "--decode-concurrency", "1", "--prompt-concurrency", "1",
                 "--prompt-cache-size", "2", "--prefill-step-size", str(step),
                 "--max-tokens", str(args.max_tokens),
                 "--chat-template-args", json.dumps({"enable_thinking": args.think})])
    from mlx_lm import load, stream_generate
    start = perf_counter()
    model, tokenizer = load(str(path), trust_remote_code=False,
                            tokenizer_config={"trust_remote_code": False})
    load_seconds = perf_counter() - start
    print(f"Model loaded in {load_seconds:.2f} s", flush=True)
    if args.action == "ask":
        ids = chat(tokenizer, args.prompt, args.think)
        if len(ids) + args.max_tokens > 16384:
            raise SystemExit("Shorten this request to at most 16,384 tokens including output.")
        _, stats = measure(stream_generate, model, tokenizer, ids, step, args.max_tokens, True)
        print("\n" + json.dumps(stats))
        return
    answer, _ = measure(stream_generate, model, tokenizer, chat(tokenizer, CHECK), 512, 32)
    if answer != "42":
        raise SystemExit(f"Expected 42, received {answer!r}. Inspect template. No new preset saved.")
    print("Arithmetic check passed.", flush=True)
    swap_start = sysctl("vm.swapusage")
    print("Before trials:", swap_start, flush=True)
    result = tune(stream_generate, model, tokenizer, args.tokens, args.trials)
    result.update(meta, snapshot_seconds=snapshot_seconds, load_seconds=load_seconds,
                  timestamp=datetime.now(timezone.utc).isoformat(), arithmetic="passed")
    result.update(swap_before=swap_start, swap_after=sysctl("vm.swapusage"))
    print("After trials:", result["swap_after"], flush=True)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(output)
    print(json.dumps(result["ranking"], indent=2))
    print(f"Selected prefill step {result['selected_step']}. Saved {output}")


if __name__ == "__main__":
    main()
