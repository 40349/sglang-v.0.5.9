"""Selective recompute: recompute the reused tokens whose keys moved most.

Layers ``[0, TOPK_LAYER]`` run each prompt from its probe start on (the probe): past the
exact prefix of a sparse layout, past the reused prefix of any other request. Every row
writes the K/V it computes into its own slot, a reused row over its copied KV. Each
scored layer ranks the reused rows still running by how far their key moved from the
cached one, keeps the top ``TOPK_RATIOS[i]`` of the request's reused tokens, and the
layers after it run only the fresh plus kept rows.

Counts, offsets and allocations are fixed before the forward; only the choice of
positions is made on the device.
"""

from __future__ import annotations

import bisect
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

logger = logging.getLogger(__name__)

# Rows scored per step, bounding the fp32 temporaries.
SCORE_CHUNK_ROWS = 8192

# Attention weights held per step of ``AttnScore.add``, bounding its temporaries.
ATTN_CHUNK_WEIGHTS = 1 << 27


def _to_device(values: List[int], device) -> torch.Tensor:
    """``values`` as an int64 tensor on ``device``, copied without a host sync."""
    return torch.tensor(values, dtype=torch.int64).to(device, non_blocking=True)


@dataclass
class BlendPlan:
    """Everything the forward needs to score and cut down, per scored layer.

    Built by ``build_plan`` before the forward. ``rows`` and ``reused`` track what is
    still running; ``select`` advances them past one scored layer.
    """

    # The scored layers, consecutive and ascending.
    check_layers: List[int]

    # Per request: probe rows, the position of the first one, and its first row in the
    # batch.
    probe_lens: List[int]
    probe_starts: List[int]
    row_offsets: List[int]

    # Per request: fresh tokens; and per scored layer, the reused tokens kept after it.
    fresh_counts: List[int]
    keep_counts: List[List[int]]

    # Per probe row: the slot its K/V is written to. Fresh rows have new slots, reused
    # rows the request's own copy.
    probe_cache_loc: torch.Tensor

    # Probe rows of the fresh positions, and of the reused ones; ``reused_ptr`` splits the
    # reused rows per request. Both ascending.
    fresh_rows: torch.Tensor
    reused_rows: torch.Tensor
    reused_ptr: List[int]

    # Per request: its row in ``req_to_token``, its length (positions 0 .. length - 1)
    # and its rid.
    req_pool_indices: Optional[List[int]] = None
    seq_lens: Optional[List[int]] = None
    rids: Optional[List[str]] = None

    # Per row of ``reused_rows``: kept at every scored layer whatever its score. None:
    # no such row.
    forced: Optional[torch.Tensor] = None
    # Per row of ``reused_rows``: the score ``select`` ranks by instead of the key change.
    external_score: Optional[torch.Tensor] = None
    # The batch's requests, given only when ``record_recomputed`` is to run.
    reqs: Optional[list] = None
    # Per request: the token ids ``AttnScore`` reads the queries of, run after the
    # request's end (``Req.attn_readers``; empty: none). None: no request has any.
    reader_ids: Optional[List[List[int]]] = None
    # Per request: the rows of ``reader_ids`` that run, after its end; and one KV slot
    # per such row, request after request. Set by ``take_probe_slots``; None: none run.
    # The scheduler frees the slots once the prefill is done.
    probe_counts: Optional[List[int]] = None
    probe_slots: Optional[torch.Tensor] = None
    # Per row of ``reused_rows``: the ``AttnRecord`` score of the slot its run was copied
    # from, 0 where no reply has read it. None: no record.
    recorded_score: Optional[torch.Tensor] = None

    # Rows still running, ascending, and the reused ones among them as indices into
    # ``reused_rows``, grouped per request. Set by ``start``.
    rows: Optional[torch.Tensor] = None
    reused: Optional[torch.Tensor] = None
    # Scored layers passed so far.
    stage: int = 0

    @property
    def batch_size(self) -> int:
        return len(self.probe_lens)

    def start(self) -> None:
        """Every probe row runs, every reused one among them."""
        self.rows = torch.arange(
            sum(self.probe_lens), dtype=torch.int64, device=self.probe_cache_loc.device
        )
        self.reused = torch.arange(
            self.reused_rows.numel(), dtype=torch.int64, device=self.rows.device
        )
        self.stage = 0

    def reused_counts(self) -> List[int]:
        """Per request: the reused rows still running."""
        if self.stage == 0:
            return [hi - lo for lo, hi in zip(self.reused_ptr, self.reused_ptr[1:])]
        return self.keep_counts[self.stage - 1]

    def lens(self) -> List[int]:
        """Per request: the rows still running."""
        if self.stage == 0:
            return list(self.probe_lens)
        return [f + k for f, k in zip(self.fresh_counts, self.keep_counts[self.stage - 1])]

    def running_keys(self, key_buffer: torch.Tensor) -> torch.Tensor:
        """The keys ``key_buffer`` holds at the slots of the reused rows still running."""
        return key_buffer[self.probe_cache_loc[self.reused_rows[self.reused]]]

    def select(self, cached: torch.Tensor, fresh: torch.Tensor) -> torch.Tensor:
        """Keep the top scorers of this scored layer, and return the running rows to keep.

        ``cached`` and ``fresh`` are this layer's keys of the reused rows still running,
        before and after the layer wrote them. The score is ``sum((fresh - cached) ** 2)``
        over heads and dims, or ``external_score`` when set. The returned indices address
        the rows that ran this layer.
        """
        keep_counts = self.keep_counts[self.stage]
        if self.external_score is not None:
            score = self.external_score[self.reused].clone()
        else:
            score = torch.empty(fresh.shape[0], dtype=torch.float32, device=fresh.device)
            for lo in range(0, fresh.shape[0], SCORE_CHUNK_ROWS):
                hi = lo + SCORE_CHUNK_ROWS
                diff = fresh[lo:hi].float() - cached[lo:hi].float()
                score[lo:hi] = diff.square_().flatten(1).sum(dim=1)
        if self.forced is not None:
            score[self.forced[self.reused]] = float("inf")

        kept: List[torch.Tensor] = []
        lo = 0
        for i, count in enumerate(self.reused_counts()):
            segment = self.reused[lo : lo + count]
            keep = keep_counts[i]
            if keep == count:
                kept.append(segment)
            elif keep > 0:
                top = torch.topk(score[lo : lo + count], k=keep).indices
                kept.append(torch.sort(segment[top]).values)
            lo += count
        reused = torch.cat(kept) if kept else self.reused[:0]

        rows = torch.sort(torch.cat([self.fresh_rows, self.reused_rows[reused]])).values
        keep_rows = torch.searchsorted(self.rows, rows)
        self.rows = rows
        self.reused = reused
        self.stage += 1
        return keep_rows

    def record_recomputed(self) -> None:
        """Set ``subctx_kv_dev_recomputed`` of each request in ``reqs`` to the positions
        of the reused rows still running, ascending. A no-op without ``reqs``.
        """
        if self.reqs is None:
            return
        kept = self.reused.tolist()
        rows = self.reused_rows[self.reused].tolist()
        lo = 0
        for i, req in enumerate(self.reqs):
            hi = bisect.bisect_left(kept, self.reused_ptr[i + 1], lo)
            shift = self.probe_starts[i] - self.row_offsets[i]
            req.subctx_kv_dev_recomputed = [r + shift for r in rows[lo:hi]]
            lo = hi


def build_plan(
    batch,
    out_cache_loc: torch.Tensor,
    ratios: List[float],
    check_layer: int,
    record_reqs: bool = False,
) -> BlendPlan:
    """Build the plan for one extend batch.

    ``out_cache_loc`` holds the fresh tokens' slots. ``ratios`` gives one scored layer
    each, from ``check_layer`` on. ``record_reqs`` gives the plan the batch's requests
    for ``record_recomputed``.
    """
    device = out_cache_loc.device

    probe_lens: List[int] = []
    probe_starts: List[int] = []
    row_offsets: List[int] = []
    fresh_counts: List[int] = []
    keep_counts: List[List[int]] = [[] for _ in ratios]

    probe_loc_parts: List[torch.Tensor] = []
    fresh_rows_parts: List[torch.Tensor] = []
    reused_rows_parts: List[torch.Tensor] = []
    reused_ptr: List[int] = [0]
    forced_parts: List[int] = []

    row_cursor = 0
    fresh_cursor = 0
    for i, req in enumerate(batch.reqs):
        start = req.sub_context_probe_start()
        rows = len(req.fill_ids) - start
        fresh = batch.subctx_fresh_positions[i]
        assert not fresh or fresh[0] >= start, (
            f"{req.rid}: computes position {fresh[0]}, before its probe start {start}"
        )

        row_offsets.append(row_cursor)
        probe_lens.append(rows)
        probe_starts.append(start)
        fresh_counts.append(len(fresh))

        fresh_t = _to_device(fresh, device)
        fresh_rows_parts.append(fresh_t - start + row_cursor)
        loc = torch.empty(rows, dtype=out_cache_loc.dtype, device=device)
        loc[fresh_t - start] = out_cache_loc[fresh_cursor : fresh_cursor + len(fresh)]
        fresh_cursor += len(fresh)

        reused = req.sub_context_reused_positions()
        assert len(fresh) + len(reused) == rows, (
            f"{req.rid}: {len(fresh)} fresh and {len(reused)} reused positions for "
            f"{rows} probe rows"
        )
        if reused:
            assert reused[0] >= start, (
                f"{req.rid}: scores position {reused[0]}, before its probe start {start}"
            )
            assert all(req.sub_context_reused_ours()), (
                f"{req.rid}: a scored run is not this request's own copy, and the probe "
                "writes over the slots it reads"
            )
            reused_t = _to_device(reused, device)
            reused_rows_parts.append(reused_t - start + row_cursor)
            loc[reused_t - start] = torch.cat(
                [s.to(device) for s in req.sub_context_reused_slots()]
            ).to(loc.dtype)
        probe_loc_parts.append(loc)
        for counts, n in zip(keep_counts, req.sub_context_topk_counts(ratios)):
            counts.append(n)
        forced_parts.extend(reused_ptr[-1] + j for j in req.sub_context_forced_rows())
        reused_ptr.append(reused_ptr[-1] + len(reused))
        row_cursor += rows

    forced = None
    if forced_parts:
        forced = torch.zeros(reused_ptr[-1], dtype=torch.bool, device=device)
        forced[_to_device(forced_parts, device)] = True

    record = getattr(getattr(batch, "tree_cache", None), "attn_record", None)
    recorded_score = None
    if record is not None:
        parts = []
        for req in batch.reqs:
            scores = [record.slot_score[s.long()] for s in req.sub_context_run_sources()]
            req.attn_record_sources = sum(s.numel() for s in scores)
            req.attn_record_unread = None
            if scores:
                part = torch.cat(scores)
                req.attn_record_unread = torch.isnan(part).sum()
                parts.append(torch.nan_to_num(part, nan=0.0))
        recorded_score = (
            torch.cat(parts)
            if parts
            else torch.empty(0, dtype=torch.float32, device=device)
        )

    empty = torch.empty(0, dtype=torch.int64, device=device)
    return BlendPlan(
        check_layers=list(range(check_layer, check_layer + len(ratios))),
        probe_lens=probe_lens,
        probe_starts=probe_starts,
        row_offsets=row_offsets,
        fresh_counts=fresh_counts,
        keep_counts=keep_counts,
        probe_cache_loc=torch.cat(probe_loc_parts),
        fresh_rows=torch.cat(fresh_rows_parts) if fresh_rows_parts else empty,
        reused_rows=torch.cat(reused_rows_parts) if reused_rows_parts else empty,
        reused_ptr=reused_ptr,
        req_pool_indices=[req.req_pool_idx for req in batch.reqs],
        seq_lens=[len(req.fill_ids) for req in batch.reqs],
        rids=[req.rid for req in batch.reqs],
        forced=forced,
        recorded_score=recorded_score,
        reqs=list(batch.reqs) if record_reqs else None,
        reader_ids=(
            [list(req.attn_readers or ()) for req in batch.reqs]
            if any(req.attn_readers for req in batch.reqs)
            else None
        ),
    )


def take_probe_slots(plan: BlendPlan, max_len: int, alloc) -> None:
    """Give ``plan`` its probe rows: per request, its ``reader_ids`` cut to the
    positions below ``max_len``, none for a request without reused rows; and their KV
    slots from ``alloc(n)``, which returns None when it has no room. A no-op without
    reader ids; with no room, no probe row runs."""
    if plan.reader_ids is None:
        return
    counts = [
        min(len(ids), max(0, max_len - seq_len)) if hi > lo else 0
        for ids, seq_len, lo, hi in zip(
            plan.reader_ids, plan.seq_lens, plan.reused_ptr, plan.reused_ptr[1:]
        )
    ]
    total = sum(counts)
    if total == 0:
        return
    slots = alloc(total)
    if slots is None:
        logger.warning(
            "subctx attn score: no room for %d probe rows; the computed rows read",
            total,
        )
        return
    plan.probe_counts = counts
    plan.probe_slots = slots


def reader_attention_sq(
    q: torch.Tensor, k: torch.Tensor, qpos: torch.Tensor, scaling: float
) -> torch.Tensor:
    """Per key position, the sum over the readers of the square of the attention weight
    each gives it, averaged over heads. ``q`` [readers, heads, dim] holds the readers'
    post-RoPE queries, at positions ``qpos``; ``k`` [keys, kv heads, dim] the keys of
    positions 0 .. keys - 1. A reader attends to the keys up to its own position. Computed
    in fp32 or wider."""
    dtype = torch.promote_types(q.dtype, torch.float32)
    k = k.to(dtype)
    key_len, hkv = k.shape[0], k.shape[1]
    n, heads = q.shape[0], q.shape[1]
    qr = q.to(dtype).reshape(n, hkv, heads // hkv, q.shape[-1])
    keypos = torch.arange(key_len, device=k.device)
    sq = torch.zeros(key_len, dtype=dtype, device=k.device)
    step = max(1, ATTN_CHUNK_WEIGHTS // (heads * key_len))
    for a in range(0, n, step):
        s = torch.einsum("nkgd,lkd->kgnl", qr[a : a + step], k) * scaling
        s.masked_fill_(keypos[None, :] > qpos[a : a + step, None], float("-inf"))
        w = torch.softmax(s, dim=-1).mean(dim=(0, 1))
        sq += w.square().sum(dim=0)
        del s, w
    return sq


class AttnScore:
    """Per reused row of a plan: the attention its request's readers give it.

    Per score layer, the attention weight of each reader on the row's position,
    averaged over heads, then the L2 norm over the readers; ``score`` holds the mean
    over the score layers. A request's readers are its ``probe_counts[i]`` probe rows,
    run after its end, when that count is set; else its computed rows. Of either, the
    last ``readers`` when ``readers`` is set. ``add`` is fed each score layer's queries:
    of the plan's rows still running, after a scored layer kept no reused row; then,
    with ``probing`` set, of the probe rows, request after request.
    """

    def __init__(
        self,
        plan: BlendPlan,
        req_to_token: torch.Tensor,
        key_buffer,
        layers: List[int],
        readers: int,
    ):
        self.plan = plan
        self.req_to_token = req_to_token
        self.key_buffer = key_buffer
        self.layers = set(layers)
        self.num_layers = len(self.layers)
        self.readers = readers
        self.score = torch.zeros(
            plan.reused_rows.numel(),
            dtype=torch.float32,
            device=plan.probe_cache_loc.device,
        )
        # Per request: its probe rows, at positions seq_len .. seq_len + count - 1.
        self.probe_counts = [0] * plan.batch_size
        # Whether the queries ``add`` is fed are the probe rows'.
        self.probing = False
        # With ``probing``: per request, the slot of each position, probe rows included.
        self.probe_table: Optional[torch.Tensor] = None
        # Per request: the reader rows of the last layer added.
        self.reader_counts = [0] * plan.batch_size

    def add(self, layer_id: int, q: torch.Tensor, scaling: float) -> None:
        """Add score layer ``layer_id``. ``q`` [rows, heads, dim] holds the post-RoPE
        queries of the rows running: ``plan.rows``, or with ``probing`` the probe rows.
        This layer's keys of every position they see are in the pool, through
        ``req_to_token``, or with ``probing`` ``probe_table``. Other layers are ignored."""
        if layer_id not in self.layers:
            return
        plan = self.plan
        if self.probing:
            lens = self.probe_counts
        else:
            assert (
                plan.reused.numel() == 0
            ), "attention is read while reused rows still run"
            lens = plan.lens()
        keys_all = self.key_buffer(layer_id)
        dtype = torch.promote_types(q.dtype, torch.float32)
        row = 0
        for i, n in enumerate(lens):
            lo, hi = plan.reused_ptr[i], plan.reused_ptr[i + 1]
            n_read = min(n, self.readers) if self.readers else n
            first = row + n - n_read
            row += n
            if hi == lo or n_read == 0 or self.probing != (self.probe_counts[i] > 0):
                continue
            self.reader_counts[i] = n_read
            seq_len = plan.seq_lens[i]
            shift = plan.probe_starts[i] - plan.row_offsets[i]
            if self.probing:
                key_len = seq_len + n
                qpos = torch.arange(
                    key_len - n_read, key_len, device=q.device, dtype=torch.int64
                )
            else:
                key_len = seq_len
                qpos = plan.rows[first : first + n_read] + shift
            if self.probing:
                slots = self.probe_table[i, :key_len].long()
            else:
                slots = self.req_to_token[plan.req_pool_indices[i], :key_len].long()
            sq = reader_attention_sq(
                q[first : first + n_read].to(dtype), keys_all[slots], qpos, scaling
            )
            reused_pos = plan.reused_rows[lo:hi] + shift
            self.score[lo:hi] += sq[reused_pos].sqrt().float() / self.num_layers


def attach_attn_score(model, score: AttnScore) -> list:
    """Forward hooks on ``model``'s attention modules of the score layers that pass
    their queries to ``score.add``; remove them when done. None on a model without
    such modules."""
    from sglang.srt.layers.radix_attention import RadixAttention

    if not isinstance(model, torch.nn.Module):
        return []
    hooks = []
    for module in model.modules():
        if isinstance(module, RadixAttention) and module.layer_id in score.layers:
            assert not module.logit_cap, "the attention score ignores logit capping"

            def hook(mod, args, kwargs, _output):
                q = args[0] if args else kwargs["q"]
                score.add(
                    mod.layer_id,
                    q.reshape(q.shape[0], mod.tp_q_head_num, mod.qk_head_dim),
                    mod.scaling,
                )

            hooks.append(module.register_forward_hook(hook, with_kwargs=True))
    return hooks


class AttnRecord:
    """Per KV slot: the attention the first reply decoded after its token gives it, NaN
    until that reply finishes.

    The score is ``AttnScore``'s, over the reply's first ``readers`` decoded tokens: per
    score layer the head-mean attention weight, L2 norm over the readers, then the mean
    over the layers. A decode stores each recorded request's queries at the score layers
    in the request's lane (``write_queries``); ``finish`` scores the request's prompt with
    them and writes the score into the slots no reply has read yet. Every forward marks
    the slots it writes as unread (``mark_unread``, and ``write_queries`` for a decode).
    """

    def __init__(
        self,
        num_slots: int,
        num_req_slots: int,
        layers: List[int],
        heads: int,
        head_dim: int,
        lanes: int,
        readers: int,
        key_buffer,
        dtype: torch.dtype,
        device,
    ):
        self.layers = list(layers)
        self.index = {layer: i for i, layer in enumerate(self.layers)}
        self.readers = readers
        self.key_buffer = key_buffer
        # Per score layer: the softmax scale of its attention.
        self.scaling: Dict[int, float] = {}
        self.slot_score = torch.full(
            (num_slots,), float("nan"), dtype=torch.float32, device=device
        )
        # Per lane, decoded token, score layer: its post-RoPE query. Lane ``lanes`` takes
        # the writes of rows that record nothing.
        self.queries = torch.zeros(
            (lanes + 1, readers, len(self.layers), heads, head_dim),
            dtype=dtype,
            device=device,
        )
        self.scratch_lane = lanes
        # Per req_to_token row: its request's lane (-1: none) and the position of the
        # request's first decoded token.
        self.lane_of = torch.full((num_req_slots,), -1, dtype=torch.int64, device=device)
        self.start_of = torch.zeros(num_req_slots, dtype=torch.int64, device=device)
        self.free_lanes = list(range(lanes - 1, -1, -1))
        # Requests that found no free lane and have not got one since, counted since start.
        self.no_lane = 0
        # Log each finished request's count of reused rows no reply had read (a host sync).
        self.log_unread = True

    @property
    def bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.slot_score, self.queries, self.lane_of, self.start_of)
        )

    def attach(self, model) -> list:
        """Forward hooks on ``model``'s attention modules of the score layers that pass
        a decode's queries to ``write_queries``."""
        from sglang.srt.layers.radix_attention import RadixAttention

        hooks = []
        for module in model.modules():
            if isinstance(module, RadixAttention) and module.layer_id in self.index:
                assert not module.logit_cap, "the attention score ignores logit capping"
                self.scaling[module.layer_id] = module.scaling

                def hook(mod, args, kwargs, _output):
                    forward_batch = args[3] if len(args) > 3 else kwargs["forward_batch"]
                    if not forward_batch.forward_mode.is_decode():
                        return
                    q = args[0] if args else kwargs["q"]
                    self.write_queries(
                        mod.layer_id,
                        q.reshape(q.shape[0], mod.tp_q_head_num, mod.qk_head_dim),
                        forward_batch,
                    )

                hooks.append(module.register_forward_hook(hook, with_kwargs=True))
        assert len(self.scaling) == len(self.layers), (
            f"attention modules found for layers {sorted(self.scaling)} of {self.layers}"
        )
        return hooks

    def write_queries(self, layer_id: int, q: torch.Tensor, forward_batch) -> None:
        """Store a decode's queries ``q`` [rows, heads, dim] at score layer ``layer_id``:
        each row's, at its request's lane and its index past the request's first decoded
        token, when the request has a lane and the index is below ``readers``. Padded
        rows (slot 0) store nothing. At the first score layer, mark the decode's slots
        unread. Runs inside a captured graph: no host sync."""
        k = self.index[layer_id]
        loc = forward_batch.out_cache_loc
        if k == 0:
            self.mark_unread(loc)
        rows = forward_batch.req_pool_indices.long()
        lane = self.lane_of[rows]
        idx = forward_batch.positions.long() - self.start_of[rows]
        ok = (lane >= 0) & (idx >= 0) & (idx < self.readers) & (loc != 0)
        lane = torch.where(ok, lane, self.scratch_lane)
        idx = torch.where(ok, idx, 0)
        self.queries[lane, idx, k] = q.to(self.queries.dtype)

    def mark_unread(self, slots: torch.Tensor) -> None:
        self.slot_score.index_fill_(0, slots.long(), float("nan"))

    def start(self, reqs) -> None:
        """Before an extend batch: give each request a lane if it has none and one is
        free, and set its first decoded position to its length after this pass. A
        document block, a request decoding at most one token and a retracted request
        (lane -2) get no lane. A request that finds none waits for one (lane -3) and
        counts in ``no_lane`` until it gets one."""
        if not reqs:
            return
        for req in reqs:
            max_new = req.sampling_params.max_new_tokens
            if req.attn_record_lane in (-1, -3) and not req.doc_block and (
                max_new is None or max_new > 1
            ):
                if self.free_lanes:
                    if req.attn_record_lane == -3:
                        self.no_lane -= 1
                    req.attn_record_lane = self.free_lanes.pop()
                elif req.attn_record_lane == -1:
                    req.attn_record_lane = -3
                    self.no_lane += 1
                    if self.no_lane == 1:
                        logger.warning(
                            "subctx attn record: all %d lanes busy; %s waits for one",
                            self.scratch_lane,
                            req.rid,
                        )
            req.attn_record_start = len(req.fill_ids)
        device = self.lane_of.device
        rows = _to_device([req.req_pool_idx for req in reqs], device)
        self.lane_of[rows] = _to_device(
            [max(req.attn_record_lane, -1) for req in reqs], device
        )
        self.start_of[rows] = _to_device([req.attn_record_start for req in reqs], device)

    def finish(self, req, req_to_token: torch.Tensor) -> None:
        """For a finished request: score its prompt with its stored queries, write the
        score into the prompt's unread slots, and free its lane. A request not finished
        (retracted or released early) frees any lane it holds and records nothing from
        then on (lane -2). A no-op for a finished request without a lane."""
        lane = req.attn_record_lane
        if not req.finished():
            if lane >= 0:
                self.free_lanes.append(lane)
                self.lane_of[req.req_pool_idx].fill_(-1)
            if lane != -2:
                logger.info(
                    "subctx attn record: rid=%s released unfinished, records nothing",
                    req.rid,
                )
            req.attn_record_lane = -2
            return
        if lane < 0:
            return
        req.attn_record_lane = -1
        self.lane_of[req.req_pool_idx].fill_(-1)
        start = req.attn_record_start
        prompt = len(req.origin_input_ids)
        fed = prompt + len(req.output_ids) - 1
        n = min(self.readers, fed - start)
        if n > 0 and start > 0:
            slots = req_to_token[req.req_pool_idx, : start + n].long()
            qpos = torch.arange(start, start + n, device=slots.device)
            score = torch.zeros(start + n, dtype=torch.float32, device=slots.device)
            for k, layer in enumerate(self.layers):
                sq = reader_attention_sq(
                    self.queries[lane, :n, k],
                    self.key_buffer(layer)[slots],
                    qpos,
                    self.scaling[layer],
                )
                score += sq.sqrt().float() / len(self.layers)
            w = min(start, prompt)
            cur = self.slot_score[slots[:w]]
            self.slot_score[slots[:w]] = torch.where(torch.isnan(cur), score[:w], cur)
        self.free_lanes.append(lane)
        unread = req.attn_record_unread
        if unread is None:
            unread = 0
        elif self.log_unread:
            unread = int(unread)
        else:
            unread = -1
        logger.info(
            "subctx attn record: rid=%s prompt=%d start=%d readers=%d reused=%d "
            "unread=%d no_lane=%d",
            req.rid,
            prompt,
            start,
            max(n, 0),
            req.attn_record_sources,
            unread,
            self.no_lane,
        )
