# Drafts on Two Clocks: margin-guarded batched decoding

## Install (Colab, T4 GPU runtime)

    python benchmark/setup_t4.py

## Reproduce results/practice.json

    python practice.py

This also writes `results/summary.json` (latency, exactness and engine counters per trial).
Or open `run_colab.ipynb` in Colab.

## Design entry points

| What | Where |
| --- | --- |
| Judge adapter `make_engine` | `submission.py` |
| One engine step | `Engine.step` |
| Slot KV cache | `SlotCache` |
| Batched decode and margin guard | `Engine._decode` |
| Baseline, replay driver, metrics | `practice.py` |

Variants: `optimized` batches decode; `ablation` decodes one request per forward.
Everything else is identical.

## CPU correctness check (no model download)

    python -m tests.test_engine

## Reused code

Hugging Face Transformers (Qwen2 forward, `DynamicCache`) and PyTorch.
`benchmark/` and `public-workloads.json` come from the organizers' participant kit.
AI assistance was used to write the code in this repository.
