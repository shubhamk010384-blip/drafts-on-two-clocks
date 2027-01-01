"""Run baseline, optimized and ablation on the two public traces on a Colab T4.

    python practice.py
"""
import json
import math
import statistics
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from benchmark.prepare_inputs import TARGET, TARGET_REVISION, prepare
from submission import CHUNK, make_engine

ROOT = Path(__file__).resolve().parent
TRIALS = 3


class Baseline:
    """The reference described in the brief: one request per forward."""

    def __init__(self, context):
        self.model, self.device = context.target, context.device
        self.max_active = context.max_active
        self.queue, self.active = deque(), []
        self.stats = {}

    @torch.inference_mode()
    def step(self, arrivals, emit):
        self.queue.extend(dict(a, done=0, fed=0, cache=None, last=None) for a in arrivals)
        while self.queue and len(self.active) < self.max_active:
            self.active.append(self.queue.popleft())
        for r in [r for r in self.active if r["last"] is not None]:
            self._run(r, [r["last"]], emit)
        r = next((r for r in self.active if r["last"] is None), None)
        if r is not None:
            chunk = r["prompt_ids"][r["fed"]:r["fed"] + CHUNK]
            r["fed"] += len(chunk)
            self._run(r, chunk, emit if r["fed"] == len(r["prompt_ids"]) else None)

    def _run(self, r, ids, emit):
        if r["cache"] is None:
            r["cache"] = DynamicCache(config=self.model.config)
        seen = r["cache"].get_seq_length()
        positions = torch.arange(seen, seen + len(ids), device=self.device)[None]
        logits = self.model(input_ids=torch.tensor([ids], device=self.device),
                            position_ids=positions, past_key_values=r["cache"],
                            use_cache=True, logits_to_keep=1).logits[0, -1]
        if emit is not None:
            token = int(logits.argmax())
            emit(r["request_id"], token)
            r["last"] = token
            r["done"] += 1
            if r["done"] >= r["output_tokens"]:
                self.active.remove(r)


def replay(engine, requests):
    """Replay one trace, including the pressure trigger."""
    steady = {r["request_id"] for r in requests if r.get("steady")}
    clean = lambda r: {k: r[k] for k in ("request_id", "arrival_ms", "prompt_ids", "output_tokens")}
    held = [r for r in requests if steady and not r.get("steady")]
    pending = [clean(r) for r in requests if not steady or r.get("steady")]
    tokens = {r["request_id"]: [] for r in requests}
    commits = {r["request_id"]: [] for r in requests}
    scheduled = {r["request_id"]: float(r["arrival_ms"]) for r in requests}
    left = sum(r["output_tokens"] for r in requests)
    start = time.perf_counter()
    now = lambda: (time.perf_counter() - start) * 1000

    def emit(rid, token):
        nonlocal held, left
        t = now()
        tokens[rid].append(token)
        commits[rid].append(t)
        left -= 1
        if held and rid in steady and len(tokens[rid]) == 4:
            for r in held:
                scheduled[r["request_id"]] = t + r["arrival_ms"]
                pending.append(dict(clean(r), arrival_ms=t + r["arrival_ms"]))
            held = []

    released = []
    while left:
        t = now()
        due = sorted((r for r in pending if r["arrival_ms"] <= t), key=lambda r: r["arrival_ms"])
        for r in due:
            pending.remove(r)
        released += due
        if all(len(tokens[r["request_id"]]) >= r["output_tokens"] for r in released):
            time.sleep(0.0005)
            continue
        engine.step(due, emit)
        if now() > 90_000:
            raise TimeoutError("replay exceeded 90 s")
    return dict(token_ids=tokens, scheduled_arrival_ms=scheduled, commit_ms=commits)


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def metrics(name, requests, trial):
    sched, commits = trial["scheduled_arrival_ms"], trial["commit_ms"]
    ttft = p95([commits[r][0] - sched[r] for r in commits])
    makespan = max(c[-1] for c in commits.values()) - min(sched.values())
    out = {"ttft_p95_ms": ttft, "makespan_ms": makespan}
    if name == "pressure":
        gaps = [max(b - a for a, b in zip(commits[r["request_id"]], commits[r["request_id"]][1:]))
                for r in requests if r.get("steady")]
        out["steady_gap_p95_ms"] = p95(gaps)
    return out


def main():
    assert torch.cuda.is_available(), "Run on a Colab T4."
    gpu = torch.cuda.get_device_name(0)
    assert gpu.split()[-1] == "T4", gpu
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    workloads = prepare(json.loads((ROOT / "public-workloads.json").read_text()), tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, dtype=torch.float16,
        attn_implementation="sdpa").to("cuda").eval()
    context = SimpleNamespace(target=model, device="cuda",
                              eos_id=tokenizer.eos_token_id, max_active=8)

    warmup = [dict(request_id="w0", arrival_ms=0, prompt_ids=[17] * 32, output_tokens=3),
              dict(request_id="w1", arrival_ms=0, prompt_ids=[21] * 160, output_tokens=3)]
    factories = {"baseline": lambda: Baseline(context),
                 "optimized": lambda: make_engine(context, "optimized"),
                 "ablation": lambda: make_engine(context, "ablation")}
    results = {"environment": {"gpu": gpu, "torch": torch.__version__,
                               "transformers": transformers.__version__,
                               "target_revision": TARGET_REVISION},
               "workloads": {}}
    counters = {}
    for name, requests in workloads.items():
        results["workloads"][name] = {}
        reference = None
        for variant, factory in factories.items():
            trials, summary = [], []
            for _ in range(TRIALS):
                replay(factory(), warmup)
                engine = factory()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                trial = replay(engine, requests)
                trial["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
                trials.append(trial)
                reference = reference or trial["token_ids"]
                m = metrics(name, requests, trial)
                m["exact_fraction"] = sum(trial["token_ids"][r] == reference[r]
                                          for r in reference) / len(reference)
                m["peak_mib"] = trial["peak_allocated_mib"]
                m.update(engine.stats)
                summary.append(m)
                del engine
            results["workloads"][name][variant] = {"trials": trials}
            counters[f"{name}/{variant}"] = summary
            median = {k: round(statistics.median(s[k] for s in summary), 3) for k in summary[0]}
            median["exact_fraction"] = min(s["exact_fraction"] for s in summary)
            print(name, variant, median, flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "practice.json").write_text(json.dumps(results))
    (ROOT / "results" / "summary.json").write_text(json.dumps(counters, indent=2))
    print("Wrote results/practice.json and results/summary.json")


if __name__ == "__main__":
    main()
