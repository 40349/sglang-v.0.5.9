"""Per-request K/V records (``SGLANG_SUBCTX_KV_DEV_OUT``).

Every request that finishes writes ``<n>.pt`` (n counts up from 0) into ``KV_DEV_OUT``,
a dict with its ``rid``, the token ``ids`` of its rows with KV, ``exact`` (the length of
its exact prefix), ``reused`` (the positions it read from its own copies) and
``recomputed`` (those of them recomputed past the scored layers). Without
``KV_DEV_REF`` it also holds ``k`` and ``v``, per layer the K / V of every row
``[rows, heads, head_dim]``. With it: ``match``, how many leading ids equal the
reference's, and ``dk`` and ``dv`` ``[layers, match]``, per layer and row the squared
distance of the row's K / V from the reference's, summed over heads and dims.
"""

from __future__ import annotations

import itertools
import os

import torch

from sglang.srt.utils import subctx_config

# Rows compared per step, bounding the fp32 temporaries.
_CHUNK_ROWS = 8192

_seq = itertools.count()
_ref = None


def note_layout(reqs) -> None:
    """Store on each request of an extend batch its exact prefix length and the
    positions it reads from its own copies; its recomputed positions start empty. Only
    the first extend of a request (since its last retraction) is noted.
    """
    for req in reqs:
        if req.extend_batch_idx != 0:
            continue
        if req.sub_context_layout is not None:
            req.subctx_kv_dev_exact = req.sub_context_exact_len
        else:
            req.subctx_kv_dev_exact = len(req.prefix_indices)
        req.subctx_kv_dev_reused = req.sub_context_reused_positions()
        req.subctx_kv_dev_recomputed = []


def _load_ref() -> dict:
    global _ref
    if _ref is None:
        _ref = torch.load(subctx_config.KV_DEV_REF, map_location="cpu")
    return _ref


def _common_prefix(a, b) -> int:
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


def _sq_dist(buf: torch.Tensor, slots: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Per row: the squared distance of ``buf[slots]`` from ``ref``, on the CPU."""
    out = torch.empty(len(slots), dtype=torch.float32)
    for lo in range(0, len(slots), _CHUNK_ROWS):
        hi = min(lo + _CHUNK_ROWS, len(slots))
        d = buf[slots[lo:hi]].float() - ref[lo:hi].to(buf.device).float()
        out[lo:hi] = d.square_().flatten(1).sum(dim=1).cpu()
    return out


def record(req, tree_cache) -> None:
    """Write the record of ``req``, which finished and still holds its KV."""
    n = req.kv_committed_len
    ids = (req.origin_input_ids + req.output_ids)[:n]
    slots = tree_cache.req_to_token_pool.req_to_token[req.req_pool_idx, :n].to(torch.int64)
    pool = tree_cache.token_to_kv_pool_allocator.get_kvcache()
    layers = range(pool.start_layer, pool.start_layer + pool.layer_num)
    out = {
        "rid": req.rid,
        "ids": ids,
        "exact": getattr(req, "subctx_kv_dev_exact", None),
        "reused": getattr(req, "subctx_kv_dev_reused", []),
        "recomputed": getattr(req, "subctx_kv_dev_recomputed", []),
    }
    if not subctx_config.KV_DEV_REF:
        out["k"] = [pool.get_key_buffer(l)[slots].cpu() for l in layers]
        out["v"] = [pool.get_value_buffer(l)[slots].cpu() for l in layers]
    else:
        ref = _load_ref()
        m = _common_prefix(ids, ref["ids"])
        out["match"] = m
        out["dk"] = torch.stack(
            [_sq_dist(pool.get_key_buffer(l), slots[:m], ref["k"][i]) for i, l in enumerate(layers)]
        )
        out["dv"] = torch.stack(
            [_sq_dist(pool.get_value_buffer(l), slots[:m], ref["v"][i]) for i, l in enumerate(layers)]
        )
    os.makedirs(subctx_config.KV_DEV_OUT, exist_ok=True)
    torch.save(out, os.path.join(subctx_config.KV_DEV_OUT, f"{next(_seq):05d}.pt"))
