"""Margin-guarded batched decoding for Drafts on Two Clocks.

step() = admit (FIFO, max 8) -> one batched decode -> one 128-token prefill chunk.

* Prefill runs one request per forward in 128-token chunks, as the reference does.
* Decode runs all streaming requests in ONE forward over a preallocated slot cache.
* Margin guard: batched FP16 math can differ from solo math in the last bits.
  If the two best logits are closer than MARGIN, that row is recomputed alone.
  This lowers the risk of a wrong token; it is not a proof of exactness.

The "ablation" variant changes one thing: decode uses one forward per request.
"""
from __future__ import annotations

from collections import deque

import torch
from transformers import DynamicCache

CHUNK = 128          # prefill chunk, same as the reference engine
MAX_LEN = 768 + 64   # longest prompt plus longest output (official bounds)
MARGIN = 0.25        # logit gap below which a batched token is recomputed solo


class SlotCache:
    """Preallocated KV storage, one row per active slot.

    Offers the few methods the Qwen2 forward calls on a cache.
    bind() says which rows the next single-token forward reads and extends.
    """

    def __init__(self, model, slots):
        c = model.config
        head = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        shape = (slots, c.num_key_value_heads, MAX_LEN, head)
        ref = next(model.parameters())
        self.k = [torch.zeros(shape, dtype=ref.dtype, device=ref.device)
                  for _ in range(c.num_hidden_layers)]
        self.v = [torch.zeros_like(t) for t in self.k]

    def load(self, slot, source):
        """Copy a finished prefill cache (batch of one) into a slot."""
        for i, layer in enumerate(source.layers):
            n = layer.keys.shape[2]
            self.k[i][slot, :, :n] = layer.keys[0]
            self.v[i][slot, :, :n] = layer.values[0]

    def bind(self, slots, lengths):
        """lengths = tokens already cached for each slot."""
        self.slots, self.lengths = slots, lengths
        self.width = max(lengths) + 1
        device = self.k[0].device
        self.rows = torch.tensor(slots, device=device)
        self.pos = torch.tensor(lengths, device=device)

    def update(self, key, value, layer_idx, *args, **kwargs):
        k, v = self.k[layer_idx], self.v[layer_idx]
        if len(self.slots) == 1:  # a view: same values as a normal growing cache
            s, n = self.slots[0], self.lengths[0]
            k[s, :, n] = key[0, :, 0]
            v[s, :, n] = value[0, :, 0]
            return k[s:s + 1, :, :self.width], v[s:s + 1, :, :self.width]
        k[self.rows, :, self.pos] = key[:, :, 0]
        v[self.rows, :, self.pos] = value[:, :, 0]
        return k[self.rows, :, :self.width], v[self.rows, :, :self.width]

    # Used by transformers to size the causal mask.
    def get_seq_length(self, layer_idx=0):
        return self.lengths[0]

    def get_query_offset(self, layer_idx=0):
        return self.lengths[0]

    def get_mask_sizes(self, query_length, layer_idx=0):
        return self.lengths[0] + query_length, 0


class Request:
    def __init__(self, item):
        self.id = str(item["request_id"])
        self.prompt = list(item["prompt_ids"])
        self.budget = int(item["output_tokens"])
        self.done = 0         # committed tokens
        self.fed = 0          # prompt tokens already prefilled
        self.cache = None     # temporary prefill cache
        self.slot = None
        self.length = 0       # tokens held in the slot cache
        self.last = None      # last committed token, not yet cached


class Engine:
    def __init__(self, context, batched=True, margin=MARGIN):
        self.model = context.target
        self.device = context.device
        self.max_active = context.max_active
        self.batched = batched
        self.margin = margin
        self.cache = SlotCache(self.model, self.max_active)
        self.free = list(range(self.max_active))
        self.queue = deque()
        self.active = []      # admission order
        self.stats = {"decode_forwards": 0, "decode_tokens": 0,
                      "guard_rechecks": 0, "guard_changed": 0, "prefill_chunks": 0}

    @torch.inference_mode()
    def step(self, arrivals, emit):
        self.queue.extend(Request(a) for a in arrivals)
        while self.queue and self.free:
            request = self.queue.popleft()
            request.slot = self.free.pop(0)
            self.active.append(request)
        self._decode(emit)
        self._prefill(emit)

    def _commit(self, request, token, emit):
        emit(request.id, token)
        request.done += 1
        request.last = token
        if request.done >= request.budget:
            self.active.remove(request)
            self.free.append(request.slot)

    def _forward(self, requests):
        """One new token per request. Returns logits [B, vocab]."""
        lengths = [r.length for r in requests]
        self.cache.bind([r.slot for r in requests], lengths)
        ids = torch.tensor([[r.last] for r in requests], device=self.device)
        positions = torch.tensor([[n] for n in lengths], device=self.device)
        mask = None
        if len(set(lengths)) > 1:  # hide the unused tail of shorter rows
            index = torch.arange(self.cache.width, device=self.device)
            mask = (index[None, :] <= positions)[:, None, None, :]
        self.stats["decode_forwards"] += 1
        return self.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                          past_key_values=self.cache, use_cache=True,
                          logits_to_keep=1).logits[:, -1]

    def _decode(self, emit):
        streams = [r for r in self.active if r.last is not None]
        if not streams:
            return
        groups = [streams] if self.batched else [[r] for r in streams]
        for group in groups:
            logits = self._forward(group)
            tokens = logits.argmax(-1).tolist()  # lowest ID wins a tie
            if len(group) > 1:
                top = logits.float().topk(2, dim=-1).values
                margins = (top[:, 0] - top[:, 1]).tolist()
                for i, request in enumerate(group):
                    if margins[i] < self.margin:
                        solo = int(self._forward([request]).argmax(-1))
                        self.stats["guard_rechecks"] += 1
                        self.stats["guard_changed"] += solo != tokens[i]
                        tokens[i] = solo
            for request, token in zip(group, tokens):
                request.length += 1
                self.stats["decode_tokens"] += 1
                self._commit(request, int(token), emit)

    def _prefill(self, emit):
        request = next((r for r in self.active if r.last is None), None)
        if request is None:
            return
        if request.cache is None:
            request.cache = DynamicCache(config=self.model.config)
        chunk = request.prompt[request.fed:request.fed + CHUNK]
        ids = torch.tensor([chunk], device=self.device)
        positions = torch.arange(request.fed, request.fed + len(chunk), device=self.device)[None]
        logits = self.model(input_ids=ids, position_ids=positions,
                            past_key_values=request.cache, use_cache=True,
                            logits_to_keep=1).logits[0, -1]
        request.fed += len(chunk)
        self.stats["prefill_chunks"] += 1
        if request.fed == len(request.prompt):
            token = int(logits.argmax())
            self.cache.load(request.slot, request.cache)
            request.length, request.cache = request.fed, None
            self._commit(request, token, emit)


def make_engine(context, variant):
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"unknown variant: {variant}")
    return Engine(context, batched=variant == "optimized")
