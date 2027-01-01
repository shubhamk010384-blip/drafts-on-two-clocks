"""CPU check with a tiny random Qwen2: every variant must match solo greedy decoding.

    python -m tests.test_engine
"""
import random
from types import SimpleNamespace

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from practice import Baseline, replay
from submission import Engine, make_engine


def model(dtype):
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=200, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=1024)
    config._attn_implementation = "sdpa"
    return Qwen2ForCausalLM(config).to(dtype).eval()


def trace(seed, count, steady=False):
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        length = rng.choice([1, 2, 127, 128, 129, 300, 768, rng.randint(1, 768)])
        rows.append(dict(request_id=f"r{i}", arrival_ms=rng.randint(0, 40),
                         prompt_ids=[rng.randrange(200) for _ in range(length)],
                         output_tokens=rng.choice([1, 64, rng.randint(1, 64)]),
                         steady=steady and i < 4))
        if steady and i < 4:
            rows[-1].update(arrival_ms=0, output_tokens=rng.randint(12, 64))
    return rows


def solo(context, requests):
    out = {}
    for r in requests:
        single = dict(r, arrival_ms=0, steady=False)
        out.update(replay(Baseline(context), [single])["token_ids"])
    return out


def main():
    for dtype in (torch.float32, torch.float16):
        context = SimpleNamespace(target=model(dtype), device="cpu", eos_id=0, max_active=8)
        for seed, count, steady in [(1, 3, False), (2, 14, False), (3, 12, True)]:
            requests = trace(seed, count, steady)
            expected = solo(context, requests)
            engines = {"optimized": make_engine(context, "optimized"),
                       "ablation": make_engine(context, "ablation"),
                       "no-guard": Engine(context, batched=True, margin=0.0)}
            for name, engine in engines.items():
                got = replay(engine, requests)["token_ids"]
                exact = sum(got[k] == expected[k] for k in expected)
                print(dtype, f"seed={seed} {name}: {exact}/{count} exact", engine.stats)
                assert all(len(got[k]) == len(expected[k]) for k in expected)
                if name != "no-guard":
                    assert exact == count, f"{name} mismatch"
    print("PASS")


if __name__ == "__main__":
    main()
