"""Switches and support checks for the sub-context path.

Read once from env vars at import. Only the plain device-side radix tree with
``page_size == 1`` is supported.
"""

from __future__ import annotations

import os
import re
from typing import Optional

# Baseline arm: chat requests carry no split and take the stock radix path. Unset, the
# chat path cuts each prompt by content, matches its prefix, finds its cached chunks past
# the prefix in the index, rotates the displaced ones into place and stores the request
# as one chain.
DISABLE_SUBCONTEXT = os.environ.get("SGLANG_DISABLE_SUBCONTEXT", "") not in ("", "0")

# Switches of the removed on / rot / idx arms (2026-10-14). Setting any of them is refused.
_REMOVED_SWITCHES = (
    "SGLANG_SUBCTX_SPLIT",
    "SGLANG_SUBCTX_INDEX",
    "SGLANG_SUBCONTEXT_ROTATE",
    "SGLANG_SUBCONTEXT_ROTATE_ACROSS",
    "SGLANG_SUBCTX_HASH_KEYS",
    "SGLANG_SUBCTX_INDEX_DRYRUN",
    "SGLANG_SUBCONTEXT_CACHE_OUTPUT",
)
_removed_set = [v for v in _REMOVED_SWITCHES if os.environ.get(v, "")]
if _removed_set:
    raise ValueError(
        f"{', '.join(_removed_set)}: removed with the on / rot / idx arms on 2026-10-14. "
        "The split is now always cdc (index, rotation and chain storage); unset these, "
        "and set SGLANG_DISABLE_SUBCONTEXT=1 for the stock prefix cache."
    )

# Debug: pure-torch rotation instead of the Triton kernel.
ROTATE_NATIVE = os.environ.get("SGLANG_SUBCONTEXT_ROTATE_NATIVE", "") not in ("", "0")

# Shortest chunk the index registers or reuses.
MIN_CHUNK_TOKENS = int(os.environ.get("SGLANG_SUBCTX_MIN_CHUNK", "64"))

# Block boundaries: a cut before every message, then cuts where the fingerprint of the
# next tokens is 0 mod CDC_TARGET_TOKENS, i.e. by content. CDC_TARGET_TOKENS (rounded
# down to a power of two) is the mean gap between candidate cuts; candidates closer than
# MIN_CHUNK_TOKENS to the previous cut are skipped. Blocks inside a long message average
# about MIN_CHUNK_TOKENS + CDC_TARGET_TOKENS. CDC_MAX_TOKENS is the forced cut.
CDC_TARGET_TOKENS = int(os.environ.get("SGLANG_SUBCTX_CDC_TARGET", "256"))
CDC_MAX_TOKENS = int(os.environ.get("SGLANG_SUBCTX_CDC_MAX", "1024"))

# Documents a request marks (``doc_spans``) are one block each, with no cut inside.
# "isolated": every document's KV is first computed alone from position 0, and a
# request reuses that copy, rotated into place; the request's own copy of a document is
# stored in its chain but not registered. Unset: documents are computed in the request
# that first holds them and registered there, like any other block.
_DOCS_ENV = os.environ.get("SGLANG_SUBCTX_DOCS", "")
if _DOCS_ENV not in ("", "isolated"):
    raise ValueError(f"SGLANG_SUBCTX_DOCS={_DOCS_ENV!r}; want 'isolated' or unset")
DOCS_ISOLATED = _DOCS_ENV == "isolated"

# With isolated documents: the first DOCS_HEAD tokens of each document reused alone are
# computed in place, the rest copied.
_DOCS_HEAD_ENV = os.environ.get("SGLANG_SUBCTX_DOCS_HEAD", "")
if _DOCS_HEAD_ENV and not re.fullmatch(r"[0-9]+", _DOCS_HEAD_ENV):
    raise ValueError(f"SGLANG_SUBCTX_DOCS_HEAD={_DOCS_HEAD_ENV!r}; want a token count")
DOCS_HEAD = int(_DOCS_HEAD_ENV or 0)
if DOCS_HEAD and not DOCS_ISOLATED:
    raise ValueError("SGLANG_SUBCTX_DOCS_HEAD needs SGLANG_SUBCTX_DOCS=isolated")

# Fractions of the reused tokens to recompute, picked by how far their key moved, one per
# scored layer ("0.3,0.2,0.15"): the i-th is taken at layer TOPK_LAYER + i from the tokens
# the previous one kept, and the last holds for the layers after. 0 recomputes nothing;
# 1.0 recomputes every reused token.
_TOPK_RATIO_ENV = os.environ.get("SGLANG_SUBCTX_TOPK_RATIO", "0")
try:
    TOPK_RATIOS = tuple(float(r) for r in _TOPK_RATIO_ENV.split(","))
except ValueError:
    raise ValueError(
        f"SGLANG_SUBCTX_TOPK_RATIO={_TOPK_RATIO_ENV!r}; want comma-separated fractions, "
        "e.g. 0.15 or 0.3,0.2,0.15"
    ) from None

# First layer whose fresh and cached keys are compared. At layer 0 every score is 0.
TOPK_LAYER = int(os.environ.get("SGLANG_SUBCTX_TOPK_LAYER", "1"))

# Reused tokens recomputed on top of the top-k picks, counted back from the end of a
# position-contiguous run of reused tokens: "tailN" the last N of every run, "lastN" the
# last N of the run nearest the prompt end. Empty: none.
TOPK_TAIL = os.environ.get("SGLANG_SUBCTX_TOPK_TAIL", "")
_tail = re.fullmatch(r"(tail|last)([1-9][0-9]*)", TOPK_TAIL)
if TOPK_TAIL and _tail is None:
    raise ValueError(
        f"SGLANG_SUBCTX_TOPK_TAIL={TOPK_TAIL!r}; want tailN or lastN, e.g. tail10"
    )
TOPK_TAIL_TOKENS = int(_tail.group(2)) if _tail else 0
TOPK_TAIL_LAST_ONLY = bool(_tail) and _tail.group(1) == "last"

# What the reused tokens are ranked by. Empty: how far their key moved at TOPK_LAYER.
# "attn": the attention the request's computed tokens give them, "attnN": that of its
# last N computed tokens; per score layer the head-mean attention weight, L2 norm over
# those tokens, then the mean over the score layers (InfoFlowKV's score). It is read
# from a first pass that recomputes no reused token past TOPK_LAYER and stops after
# the last score layer; the prefill then runs again, recomputing the top-ranked ones.
# "attn-think": "attn", and the chat path sends the previous <think>, else the first user
# message, as a request's attn_readers, whose attention is then the one read.
# "attn-dec": no first pass; a reused token is ranked by the score its source slot holds:
# that of the first ATTN_DEC_READERS tokens of the first reply decoded after the source's
# token, recorded as that reply is decoded (``AttnRecord``); 0 for a source no reply read.
TOPK_SCORE = os.environ.get("SGLANG_SUBCTX_TOPK_SCORE", "")
_score = re.fullmatch(r"attn([1-9][0-9]*|-think|-dec)?", TOPK_SCORE)
if TOPK_SCORE and _score is None:
    raise ValueError(
        f"SGLANG_SUBCTX_TOPK_SCORE={TOPK_SCORE!r}; want attn, attnN (e.g. attn16), "
        "attn-think or attn-dec"
    )
# Whether the chat path sends the previous <think>, else the first user message, as
# attn_readers.
CHAT_THINK_READERS = TOPK_SCORE == "attn-think"
# Whether the score is the one recorded while the replies are decoded.
ATTN_DECODE = TOPK_SCORE == "attn-dec"
if ATTN_DECODE and DOCS_ISOLATED:
    raise ValueError(
        "SGLANG_SUBCTX_TOPK_SCORE=attn-dec reads a document's score at the copy computed "
        "alone, which no reply reads; unset SGLANG_SUBCTX_DOCS"
    )
# Computed tokens whose attention is read, counted back from the prompt end; 0: all.
ATTN_READERS = (
    int(_score.group(1) or 0)
    if _score and not CHAT_THINK_READERS and not ATTN_DECODE
    else 0
)
# With ATTN_DECODE: decoded tokens per reply whose queries are kept, from its first on.
ATTN_DEC_READERS = 1024
# With ATTN_DECODE: requests recorded at once; a request past them records nothing.
ATTN_DEC_LANES = 32

# Score layers of TOPK_SCORE, "first-last" inclusive. Empty: the layers at the relative
# depth of InfoFlowKV's 22-25 of 40 (``attn_score_layers``).
ATTN_LAYERS = os.environ.get("SGLANG_SUBCTX_ATTN_LAYERS", "")
_attn_layers = re.fullmatch(r"([0-9]+)-([0-9]+)", ATTN_LAYERS)
if ATTN_LAYERS and (_attn_layers is None or int(_attn_layers.group(1)) > int(_attn_layers.group(2))):
    raise ValueError(
        f"SGLANG_SUBCTX_ATTN_LAYERS={ATTN_LAYERS!r}; want first-last, e.g. 26-30"
    )

# Per-request K/V records: every request that finishes, except a document computed alone
# (DOCS=isolated), writes one file into KV_DEV_OUT.
# Without KV_DEV_REF the file holds the request's token ids and K/V at every layer; with
# KV_DEV_REF (a file of that kind) it holds, per layer and row, the squared distance of the
# request's K and V from the reference's, and the request's reused and recomputed positions.
KV_DEV_OUT = os.environ.get("SGLANG_SUBCTX_KV_DEV_OUT", "")
KV_DEV_REF = os.environ.get("SGLANG_SUBCTX_KV_DEV_REF", "")


def topk_active() -> bool:
    """Whether any reused token is recomputed."""
    return TOPK_RATIOS[0] > 0.0 and not DISABLE_SUBCONTEXT


def topk_check_layers() -> range:
    """The scored layers, one per ratio in ``TOPK_RATIOS``."""
    return range(TOPK_LAYER, TOPK_LAYER + len(TOPK_RATIOS))


def attn_score_layers(num_layers: int) -> range:
    """The layers ``TOPK_SCORE`` reads attention at: ``ATTN_LAYERS``, or by default
    those at the relative depth 22/40 to 25/40 of ``num_layers``."""
    if _attn_layers is not None:
        return range(int(_attn_layers.group(1)), int(_attn_layers.group(2)) + 1)
    return range(int(num_layers * 22 / 40 + 0.5), int(num_layers * 25 / 40 + 0.5) + 1)


if not all(0.0 <= r <= 1.0 for r in TOPK_RATIOS):
    raise ValueError(
        f"SGLANG_SUBCTX_TOPK_RATIO={TOPK_RATIOS}; want fractions in [0, 1]"
    )

if any(b > a for a, b in zip(TOPK_RATIOS, TOPK_RATIOS[1:])):
    raise ValueError(
        f"SGLANG_SUBCTX_TOPK_RATIO={TOPK_RATIOS}; each scored layer picks from the "
        "tokens the previous one kept, so the ratios must not increase"
    )

if TOPK_RATIOS[0] > 0.0 and DISABLE_SUBCONTEXT:
    raise ValueError(
        "SGLANG_SUBCTX_TOPK_RATIO recomputes reused chunks, and SGLANG_DISABLE_SUBCONTEXT=1 "
        "reuses none: leave the ratio at 0"
    )

if TOPK_LAYER < 0:
    raise ValueError(f"SGLANG_SUBCTX_TOPK_LAYER={TOPK_LAYER}; want a layer index")

if TOPK_TAIL and not 0.0 < TOPK_RATIOS[0] < 1.0:
    raise ValueError(
        f"SGLANG_SUBCTX_TOPK_TAIL={TOPK_TAIL!r} adds to the top-k picks; want a "
        f"SGLANG_SUBCTX_TOPK_RATIO in (0, 1), not {TOPK_RATIOS[0]}"
    )

if TOPK_SCORE and (len(TOPK_RATIOS) != 1 or not TOPK_RATIOS[0] > 0.0):
    raise ValueError(
        f"SGLANG_SUBCTX_TOPK_SCORE={TOPK_SCORE!r} ranks the reused tokens once; want one "
        f"SGLANG_SUBCTX_TOPK_RATIO in (0, 1], not {_TOPK_RATIO_ENV!r}"
    )

if ATTN_LAYERS and not TOPK_SCORE:
    raise ValueError(
        "SGLANG_SUBCTX_ATTN_LAYERS sets the layers SGLANG_SUBCTX_TOPK_SCORE reads; set that too"
    )

if KV_DEV_REF and not KV_DEV_OUT:
    raise ValueError(
        "SGLANG_SUBCTX_KV_DEV_REF is compared against in the records written to "
        "SGLANG_SUBCTX_KV_DEV_OUT; set that too"
    )

if TOPK_LAYER == 0 and 0.0 < TOPK_RATIOS[0] < 1.0:
    raise ValueError(
        "SGLANG_SUBCTX_TOPK_LAYER=0 would score every token identically: layer 0's "
        "key depends only on the token and its position, so every deviation is zero. "
        "Use layer 1 or later. (Layer 0 is allowed at ratio 1.0, where the score "
        "decides nothing.)"
    )


def unsupported_reason(tree_cache) -> Optional[str]:
    """Return why ``tree_cache`` cannot serve sub-contexts, or None if it can.

    Explains a False from ``supports_sub_contexts``.
    """
    from sglang.srt.mem_cache.radix_cache import RadixCache

    if tree_cache.supports_sub_contexts():
        return None
    if not isinstance(tree_cache, RadixCache):
        return (
            f"the {type(tree_cache).__name__} prefix cache does not implement the "
            "sub-context chain storage (--disable-radix-cache, hybrid SWA/mamba "
            "pools and the experimental C++ radix tree all select such a cache)"
        )
    if type(tree_cache) is not RadixCache:
        return (
            f"{type(tree_cache).__name__} extends the radix cache with a tier the "
            "sub-context chain storage does not maintain (e.g. the host tier of "
            "--enable-hierarchical-cache)"
        )
    if tree_cache.disable:
        return "prefix caching is disabled (--disable-radix-cache)"
    if tree_cache.page_size != 1:
        return (
            f"page_size is {tree_cache.page_size}, the sub-context path needs 1"
        )
    if tree_cache.is_eagle:
        return "EAGLE speculative decoding rewrites the radix keys into bigrams"
    return "the prefix cache reports no sub-context support"


def sparse_prefill_unsupported_reason(model_runner) -> Optional[str]:
    """Return why a prefill cannot place reused blocks freely, or None if it can.

    Each case below would attend to the wrong keys without raising.
    """
    backend = model_runner.server_args.get_attention_backends()[0]
    if backend != "triton":
        return (
            f"the {backend} prefill attention backend applies causality by index; "
            "only triton takes the per-position mask a scattered prefill needs "
            "(--attention-backend triton)"
        )
    if model_runner.sliding_window_size is not None and model_runner.sliding_window_size > 0:
        return (
            "sliding-window attention derives each key's absolute position from the "
            "prefix length, which a prefill with holes in it does not have"
        )
    if model_runner.server_args.enable_mixed_chunk:
        return (
            "mixed chunked prefill appends decode tokens to a prefill batch, and a "
            "scattered prefill passes positions for its prefill tokens only "
            "(drop --enable-mixed-chunk)"
        )
    if model_runner.server_args.enable_piecewise_cuda_graph:
        return (
            "piecewise CUDA graphs capture a prefill's shapes, and the mask a "
            "scattered prefill builds is sized per request "
            "(--disable-piecewise-cuda-graph)"
        )
    return None


def rotation_unsupported_reason(model_runner, tree_cache) -> Optional[str]:
    """Return why cached K cannot be re-rotated here, or None if it can.

    Structural checks first; then ``rope_delta_composable_reason`` tests the identity
    on the model's own RoPE module.
    """
    from sglang.srt.layers.rotary_embedding import (
        LinearScalingRotaryEmbedding,
        MRotaryEmbedding,
    )
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.mem_cache.rotate_kv import (
        find_rotary_embedding,
        rope_delta_composable_reason,
    )

    sub_context = unsupported_reason(tree_cache)
    if sub_context is not None:
        return f"sub-contexts are unsupported ({sub_context})"

    rotary, why = find_rotary_embedding(model_runner.model)
    if rotary is None:
        return why

    if isinstance(rotary, MRotaryEmbedding):
        return (
            "mrope addresses a position with a 3-vector (text/height/width); the "
            "sub-context offsets are scalars, so there is no one delta to rotate by"
        )
    if isinstance(rotary, LinearScalingRotaryEmbedding):
        return (
            "linear scaling concatenates one cos_sin_cache per scaling factor, so a "
            "row index is a position plus a per-request offset and a delta can "
            "cross into a different cache"
        )

    if not rotary.is_neox_style:
        return "the model uses GPT-J interleaved RoPE, not the neox pairing"
    if rotary.rotary_dim != rotary.head_size:
        return (
            f"partial rotary ({rotary.rotary_dim} of {rotary.head_size} dims); the "
            "rotation kernel assumes the whole head rotates"
        )

    pool = model_runner.token_to_kv_pool
    if not isinstance(pool, MHATokenToKVPool):
        return f"the {type(pool).__name__} KV pool has no plain per-layer K buffer"
    if pool.store_dtype != pool.dtype:
        return (
            f"the KV cache is stored as {pool.store_dtype} for a {pool.dtype} cache "
            "(quantized); rotating would need a dequant/requant round trip"
        )
    if pool.head_dim != rotary.head_size:
        return f"pool head_dim {pool.head_dim} != rope head_size {rotary.head_size}"

    # Last: runs the model's RoPE.
    return rope_delta_composable_reason(rotary)


def topk_unsupported_reason(model_runner) -> Optional[str]:
    """Return why reused tokens cannot be selectively recomputed, or None if they can.

    The probe runs each prompt from its probe start through layers ``[0, TOPK_LAYER]``,
    then the token dimension is cut down to the selected rows at each scored layer. Each
    case below either cannot run a layer range, splits the tokens across ranks, or reads
    a token count the cut changes.
    """
    from sglang.srt.layers.dp_attention import get_attention_tp_size

    args = model_runner.server_args

    if not hasattr(model_runner.model, "forward_split_prefill"):
        return (
            f"{type(model_runner.model).__name__} does not implement "
            "forward_split_prefill, which is where the token set is cut down between "
            "the scored layers and the rest"
        )

    num_layers = model_runner.model_config.num_hidden_layers
    last = topk_check_layers()[-1]
    if last >= num_layers - 1:
        return (
            f"SGLANG_SUBCTX_TOPK_LAYER={TOPK_LAYER} with {len(TOPK_RATIOS)} ratios "
            f"scores up to layer {last}, which leaves no layer after it to recompute "
            f"({num_layers} layers)"
        )

    if TOPK_SCORE:
        from sglang.srt.layers.radix_attention import RadixAttention

        score = attn_score_layers(num_layers)
        if score[0] <= last or score[-1] >= num_layers - 1:
            return (
                f"SGLANG_SUBCTX_TOPK_SCORE reads attention at layers {score[0]}-"
                f"{score[-1]}, which must lie after the scored layer {last} and before "
                f"the last layer ({num_layers} layers)"
            )
        found = {
            m.layer_id
            for m in model_runner.model.modules()
            if isinstance(m, RadixAttention)
        }
        missing = [layer for layer in score if layer not in found]
        if missing:
            return (
                f"SGLANG_SUBCTX_TOPK_SCORE reads the queries of the attention modules of "
                f"layers {missing}, and {type(model_runner.model).__name__} has none"
            )

    if args.pp_size > 1:
        return (
            "pipeline parallelism may put the scored layer on another rank, and a "
            "layer's id is then offset from its index in this rank's stack"
        )

    # Each TP rank scores only its own heads, so ranks would select different tokens.
    if get_attention_tp_size() > 1:
        return (
            "the deviation score sums over the head dimension, which tensor "
            "parallelism splits, so each rank would select a different set of tokens "
            "and the ranks would silently disagree about which token each row is "
            "(--tp-size 1)"
        )

    # These scatter the tokens themselves across ranks.
    if args.enable_dp_attention:
        return (
            "data-parallel attention gives each rank its own slice of the tokens, so "
            "a globally chosen row index addresses a different token on each rank "
            "(--disable-dp-attention)"
        )
    if args.moe_dense_tp_size == 1:
        return (
            "--moe-dense-tp-size 1 makes the layer boundary scattered, so the hidden "
            "states to be cut down are a per-rank slice rather than every token"
        )

    if args.enable_two_batch_overlap:
        return (
            "two-batch overlap splits a batch and re-enters the layer stack per half, "
            "which the probe's single pass over the prompts does not survive"
        )
    if args.speculative_algorithm is not None:
        return (
            f"speculative decoding ({args.speculative_algorithm}) captures hidden "
            "states at full length, which the cut invalidates"
        )
    if args.enable_torch_compile:
        return (
            "torch.compile specialises on shapes, and this pass runs a different "
            "token count through the layer stack after each scored layer"
        )
    if args.enable_return_hidden_states:
        return (
            "the returned hidden states would cover only the recomputed tokens, not "
            "the prompt"
        )
    if args.enable_lora:
        return "the LoRA backend sizes its batch from extend_num_tokens"

    if ATTN_DECODE and args.enable_mixed_chunk:
        return (
            "SGLANG_SUBCTX_TOPK_SCORE=attn-dec records the queries of decode batches, and "
            "a mixed chunk decodes inside an extend batch (drop --enable-mixed-chunk)"
        )

    return None
