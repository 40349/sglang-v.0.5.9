"""Unit tests for selective recompute of reused sub-context tokens.

Checked, on the plan alone:

- every probe row writes to its own slot: a fresh row to its new slot, a reused row to
  the request's copy,
- each scored layer keeps the top scorers of the reused rows still running, nested in
  what the previous one kept, per request, with the fresh rows always kept,
- a scored run that is not the request's own copy is refused.

Checked through ``ModelRunner.forward_subctx_blend`` on a small attention model:

- at ratio 1.0 the output and every KV row match a full prefill, scored at layer 1 or 0,
- a reused token keeps its cached KV on the layers after it was dropped, and has its KV
  rewritten on every layer it ran,
- with two scored layers, the second picks by its own deviation among the first's picks.

Checked for SGLANG_SUBCTX_TOPK_SCORE (attention ranking):

- the score of each reused row is the toy model's own attention from the computed rows
  (or the last N of them) in a pass that kept no reused row, per the formula,
- the first pass leaves nothing behind: the KV and output equal a prefill handed the
  same scores, and the top scorers are the ones recomputed; at ratio 1.0 it is a full
  prefill.

Checked for SGLANG_SUBCTX_TOPK_SCORE=attn-dec (AttnRecord):

- a finished request's score is the toy model's own attention from its decoded rows,
  per the formula, written into the prompt's unread slots only,
- a decode stores only the rows of requests with a lane, within the reader limit, and
  not padded; lanes run out and come back, a retracted request keeps its lane,
- the plan ranks each reused row by its source slot's score, 0 where unread, and the
  prefill runs no first pass: it equals a prefill handed those scores.

Checked for SGLANG_SUBCTX_TOPK_TAIL and the K/V records (subctx_kv_dev):

- the forced rows are the last N of each position-contiguous reused run, or of the last,
  and are kept on top of the top scorers; the recomputed positions are recorded,
- a record holds the request's K/V, or its squared distance from a reference record.

Usage:
    python test_subctx_blend.py
    python -m pytest test_subctx_blend.py -v
"""

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

# CPU-based unit test, runs quickly on any GPU runner
register_cuda_ci(est_time=5, suite="stage-b-test-small-1-gpu")
register_amd_ci(est_time=5, suite="stage-b-test-small-1-gpu-amd")

import math
import re
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers.schedule_batch import FINISH_LENGTH, Req
from sglang.srt.mem_cache.subctx_blend import AttnRecord, build_plan, take_probe_slots
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils import subctx_config, subctx_kv_dev

NUM_LAYERS = 5
NUM_HEADS = 2
HEAD_DIM = 8
HIDDEN = NUM_HEADS * HEAD_DIM
NUM_SLOTS = 1024
VOCAB = 256
MAX_POS = 128
DTYPE = torch.float64


class FakeReqToTokenPool:
    def __init__(self, size: int = 4, max_context_len: int = MAX_POS):
        self.req_to_token = torch.zeros((size, max_context_len), dtype=torch.int64)


class FakeKVPool:
    """Per-layer K/V buffers; slots never written hold NaN."""

    def __init__(self):
        self.k_buffer = [
            torch.full((NUM_SLOTS, NUM_HEADS, HEAD_DIM), math.nan, dtype=DTYPE)
            for _ in range(NUM_LAYERS)
        ]
        self.v_buffer = [b.clone() for b in self.k_buffer]

    def get_key_buffer(self, layer_id):
        return self.k_buffer[layer_id]

    def get_value_buffer(self, layer_id):
        return self.v_buffer[layer_id]

    def set_kv_buffer(self, layer_id, loc, k, v):
        self.k_buffer[layer_id][loc] = k
        self.v_buffer[layer_id][loc] = v


class ToyModel:
    """Attention-only decoder: each layer's K/V depend on the token's own hidden state,
    and its attention reads every key at or before the query's position through
    ``req_to_token``. Layer 0's K/V depend only on the token and its position.
    """

    def __init__(self, seed: int = 0):
        g = torch.Generator().manual_seed(seed)

        def rand(*shape, scale=1.0):
            return torch.randn(*shape, generator=g, dtype=DTYPE) * scale

        self.embed = rand(VOCAB, HIDDEN)
        self.pos = rand(MAX_POS, HIDDEN, scale=0.5)
        w = HIDDEN**-0.5
        self.wq = [rand(HIDDEN, HIDDEN, scale=w) for _ in range(NUM_LAYERS)]
        self.wk = [rand(HIDDEN, HIDDEN, scale=w) for _ in range(NUM_LAYERS)]
        self.wv = [rand(HIDDEN, HIDDEN, scale=w) for _ in range(NUM_LAYERS)]
        self.wo = [rand(HIDDEN, HIDDEN, scale=w) for _ in range(NUM_LAYERS)]
        # When a dict: per layer, (request, query positions, attention) of each pass.
        self.att_log = None

    def layer(self, i, positions, hidden, fb, residual):
        residual = hidden if residual is None else hidden + residual
        q = (residual @ self.wq[i]).view(-1, NUM_HEADS, HEAD_DIM)
        k = (residual @ self.wk[i]).view(-1, NUM_HEADS, HEAD_DIM)
        v = (residual @ self.wv[i]).view(-1, NUM_HEADS, HEAD_DIM)
        pool = fb.token_to_kv_pool
        pool.set_kv_buffer(i, fb.out_cache_loc, k, v)
        score = getattr(fb, "subctx_attn_score", None)
        if score is not None:
            score.add(i, q, HEAD_DIM**-0.5)

        # Row counts and query positions as the attention metadata last saw them.
        meta = fb.attn_metadata
        out = torch.empty_like(q)
        row = 0
        for b, n in enumerate(meta.lens):
            slots = fb.req_to_token_pool.req_to_token[
                fb.req_pool_indices[b], : fb.seq_lens_cpu[b]
            ]
            keys, values = pool.k_buffer[i][slots], pool.v_buffer[i][slots]
            qp = meta.q_positions[row : row + n]
            att = torch.einsum("qhd,khd->hqk", q[row : row + n], keys) / HEAD_DIM**0.5
            visible = torch.arange(len(slots))[None, :] <= qp[:, None]
            att = att.masked_fill(~visible[None], -math.inf).softmax(-1)
            if self.att_log is not None:
                self.att_log.setdefault(i, []).append((b, qp.clone(), att.clone()))
            out[row : row + n] = torch.einsum("hqk,khd->qhd", att, values)
            row += n
        return torch.tanh(out.reshape(-1, HIDDEN) @ self.wo[i]), residual

    def forward_split_prefill(self, input_ids, positions, fb, interval, **_kwargs):
        start, end = interval
        if start == 0:
            fb.hidden_states = self.embed[input_ids] + self.pos[positions]
        for i in range(start, end):
            fb.hidden_states, fb.residual = self.layer(
                i, positions, fb.hidden_states, fb, fb.residual
            )
        if end < NUM_LAYERS:
            return None
        return fb.hidden_states + fb.residual


def init_attn_metadata(fb):
    """What the triton backend keeps from ``init_forward_metadata``: copies of the row
    counts and the query positions."""
    fb.attn_metadata = SimpleNamespace(
        lens=list(fb.extend_seq_lens_cpu), q_positions=fb.positions.clone()
    )


PROBE_SLOT0 = 900


class FakeAllocator:
    """Hands out slots from ``PROBE_SLOT0`` on, at most ``room``; records each alloc
    size and each freed tensor."""

    def __init__(self, room=NUM_SLOTS - PROBE_SLOT0):
        self.room = room
        self.allocs = []
        self.frees = []

    def alloc(self, n):
        self.allocs.append(n)
        if n > self.room:
            return None
        return torch.arange(PROBE_SLOT0, PROBE_SLOT0 + n, dtype=torch.int64)

    def free(self, slots):
        self.frees.append(slots.clone())


class FakeRunner:
    forward_subctx_blend = ModelRunner.forward_subctx_blend
    _subctx_blend_probe = ModelRunner._subctx_blend_probe
    _subctx_attn_score = ModelRunner._subctx_attn_score
    _subctx_run_probe = ModelRunner._subctx_run_probe
    _set_extend_lens = ModelRunner._set_extend_lens

    def __init__(self, model, allocator=None):
        self.model = model
        self.model_config = SimpleNamespace(num_hidden_layers=NUM_LAYERS)
        self.attn_backend = SimpleNamespace(
            init_forward_metadata=init_attn_metadata, req_to_token=None
        )
        self.token_to_kv_pool_allocator = allocator or FakeAllocator()


def make_req(
    prompt_len, layout, req_pool_idx=0, exact=0, ours=None, ids=None
) -> Req:
    """A request whose reuse lands at ``layout``: (start, end, first slot) runs, the
    first ``exact`` positions a plain prefix match. ``ours``, per run: whether its slots
    are this request's copy (default: every run past the prefix is)."""
    ids = list(ids) if ids is not None else list(range(1, prompt_len + 1))
    req = Req(
        rid=f"r{req_pool_idx}",
        origin_input_text="",
        origin_input_ids=ids,
        sampling_params=SamplingParams(max_new_tokens=8),
    )
    req.fill_ids = list(ids)
    req.req_pool_idx = req_pool_idx
    req.sub_context_layout = [
        (start, end, torch.arange(slot0, slot0 + end - start, dtype=torch.int64))
        for start, end, slot0 in layout
    ]
    req.sub_context_layout_ours = (
        list(ours) if ours is not None else [start >= exact for start, _e, _s in layout]
    )
    req.sub_context_exact_len = exact
    return req


def make_plain_req(prompt_len, prefix_slot0, prefix_len, req_pool_idx, ids=None) -> Req:
    """An ordinary request in the batch: a plain prefix, then the tokens it computes."""
    req = make_req(prompt_len, [], req_pool_idx=req_pool_idx, ids=ids)
    req.sub_context_layout = None
    req.sub_context_layout_ours = None
    req.prefix_indices = torch.arange(prefix_slot0, prefix_slot0 + prefix_len)
    return req


def lay_out(reqs, first_slot=600):
    """What ``alloc_for_extend`` leaves: fresh slots, and req_to_token filled in."""
    pool = FakeReqToTokenPool()
    fresh_positions = [r.sub_context_fresh_positions() for r in reqs]
    num_fresh = sum(len(p) for p in fresh_positions)
    out_cache_loc = torch.arange(first_slot, first_slot + num_fresh, dtype=torch.int64)
    cursor = 0
    for i, req in enumerate(reqs):
        if req.sub_context_layout is None:
            prefix = req.prefix_indices
            pool.req_to_token[req.req_pool_idx, : len(prefix)] = prefix
        for start, end, slots in req.sub_context_layout or []:
            pool.req_to_token[req.req_pool_idx, start:end] = slots
        positions = torch.tensor(fresh_positions[i], dtype=torch.int64)
        pool.req_to_token[req.req_pool_idx, positions] = out_cache_loc[
            cursor : cursor + len(positions)
        ]
        cursor += len(positions)
    batch = SimpleNamespace(
        reqs=reqs, subctx_fresh_positions=fresh_positions, req_to_token_pool=pool
    )
    return batch, out_cache_loc


def reference(model, ids):
    """Full prefill of ``ids`` from position 0: per-layer K and V, and the output."""
    n = len(ids)
    pool = FakeKVPool()
    r2t = FakeReqToTokenPool()
    r2t.req_to_token[0, :n] = torch.arange(n)
    fb = SimpleNamespace(
        token_to_kv_pool=pool,
        req_to_token_pool=r2t,
        out_cache_loc=torch.arange(n),
        positions=torch.arange(n),
        extend_seq_lens_cpu=[n],
        seq_lens_cpu=[n],
        req_pool_indices=torch.tensor([0]),
        residual=None,
    )
    init_attn_metadata(fb)
    out = model.forward_split_prefill(
        torch.tensor(ids), torch.arange(n), fb, (0, NUM_LAYERS)
    )
    keys = torch.stack([pool.k_buffer[i][:n] for i in range(NUM_LAYERS)])
    values = torch.stack([pool.v_buffer[i][:n] for i in range(NUM_LAYERS)])
    return keys, values, out


def stale(position, layer):
    """The deviation a reused token's cached KV carries on ``layer`` (none on layer 0)."""
    if layer == 0:
        return 0.0
    return 0.05 * (1 + (position * 7 + layer * 3) % 53)


class Scenario:
    """One batch through ``forward_subctx_blend``, against each request's full prefill.

    Exact prefixes hold the full prefill's KV; reused runs hold it plus ``deviation``
    from layer 1 on; fresh slots start as NaN.
    """

    def __init__(
        self,
        reqs,
        ratios,
        check_layer,
        deviation=stale,
        seed=0,
        logprob_starts=None,
        record_reqs=False,
        record_att=False,
        external_score=None,
        allocator=None,
        tree_cache=None,
    ):
        self.model = ToyModel(seed)
        self.allocator = allocator or FakeAllocator()
        self.reqs = reqs
        self.batch, out_cache_loc = lay_out(reqs)
        self.batch.tree_cache = tree_cache
        self.kv = FakeKVPool()
        self.refs = [reference(self.model, r.fill_ids) for r in reqs]
        if record_att:
            self.model.att_log = {}
        self.stale_k = {}
        for req, (keys, values, _out) in zip(reqs, self.refs):
            row = self.batch.req_to_token_pool.req_to_token[req.req_pool_idx]
            if req.sub_context_layout is None:
                held = range(len(req.prefix_indices))
            else:
                held = [p for s, e, _ in req.sub_context_layout for p in range(s, e)]
            exact = req.sub_context_probe_start()
            for p in held:
                slot = int(row[p])
                for layer in range(NUM_LAYERS):
                    shift = 0.0 if p < exact else deviation(p, layer)
                    self.kv.k_buffer[layer][slot] = keys[layer, p] + shift
                    self.kv.v_buffer[layer][slot] = values[layer, p] + shift
                    self.stale_k[(req.rid, p, layer)] = self.kv.k_buffer[layer][
                        slot
                    ].clone()

        self.plan = build_plan(
            self.batch, out_cache_loc, list(ratios), check_layer, record_reqs=record_reqs
        )
        self.plan.external_score = external_score
        take_probe_slots(self.plan, MAX_POS, self.allocator.alloc)
        starts = [r.sub_context_probe_start() for r in reqs]
        ids = [t for r, s in zip(reqs, starts) for t in r.fill_ids[s:]]
        positions = [p for r, s in zip(reqs, starts) for p in range(s, len(r.fill_ids))]
        self.fb = SimpleNamespace(
            input_ids=torch.tensor(ids),
            positions=torch.tensor(positions),
            out_cache_loc=out_cache_loc,
            token_to_kv_pool=self.kv,
            req_to_token_pool=self.batch.req_to_token_pool,
            extend_seq_lens=torch.zeros(len(reqs), dtype=torch.int32),
            extend_seq_lens_cpu=[len(r.sub_context_fresh_positions()) for r in reqs],
            seq_lens=torch.tensor([len(r.fill_ids) for r in reqs]),
            seq_lens_cpu=torch.tensor([len(r.fill_ids) for r in reqs]),
            seq_lens_sum=sum(len(r.fill_ids) for r in reqs),
            req_pool_indices=torch.tensor([r.req_pool_idx for r in reqs]),
            hidden_states=None,
            residual=None,
            subctx_blend_plan=self.plan,
            return_logprob=logprob_starts is not None,
            extend_logprob_start_lens_cpu=logprob_starts,
        )

        # Which reused positions ran each layer, recorded as the plan advances.
        self.running = {}
        select = self.plan.select

        def recording_select(cached, fresh):
            self._record()
            return select(cached, fresh)

        self.plan.select = recording_select
        self.out = FakeRunner(self.model, self.allocator).forward_subctx_blend(self.fb)
        self._record()

    def _record(self):
        plan = self.plan
        rows = plan.reused_rows[plan.reused].tolist()
        stage = plan.stage
        layers = (
            range(0, plan.check_layers[0] + 1)
            if stage == 0
            else range(
                plan.check_layers[stage - 1] + 1,
                (plan.check_layers[stage] + 1)
                if stage < len(plan.check_layers)
                else NUM_LAYERS,
            )
        )
        for layer in layers:
            self.running[layer] = set(self.position_of(r) for r in rows)

    def position_of(self, row):
        """``(rid, position)`` of a probe row."""
        plan = self.plan
        i = max(j for j, off in enumerate(plan.row_offsets) if off <= row)
        return self.reqs[i].rid, row - plan.row_offsets[i] + plan.probe_starts[i]

    def slot(self, req, position):
        return int(self.batch.req_to_token_pool.req_to_token[req.req_pool_idx, position])


class TestPlan(unittest.TestCase):
    def test_every_probe_row_writes_to_its_own_slot(self):
        # [4, 20) reused from slot 500 on; [0, 4) and [20, 32) fresh.
        req = make_req(32, [(4, 20, 500)])
        batch, fresh_loc = lay_out([req])
        plan = build_plan(batch, fresh_loc, [0.25], 1)

        loc = plan.probe_cache_loc
        self.assertEqual(loc[plan.reused_rows].tolist(), list(range(500, 516)))
        fresh = torch.tensor(req.sub_context_fresh_positions())
        self.assertEqual(loc[fresh].tolist(), fresh_loc.tolist())
        self.assertEqual(sorted(loc.tolist()), sorted(set(loc.tolist())))

    def test_counts_are_per_request_and_per_scored_layer(self):
        first = make_req(16, [(2, 10, 500)], req_pool_idx=0)
        second = make_req(32, [(4, 20, 600)], req_pool_idx=1)
        batch, fresh_loc = lay_out([first, second], first_slot=700)
        plan = build_plan(batch, fresh_loc, [0.5, 0.25], 1)
        self.assertEqual(plan.check_layers, [1, 2])
        self.assertEqual(plan.keep_counts, [[4, 8], [2, 4]])
        self.assertEqual(plan.fresh_counts, [8, 16])
        plan.start()
        self.assertEqual(plan.lens(), [16, 32])

    def test_selection_keeps_the_top_scorers_nested_and_the_fresh_rows(self):
        first = make_req(16, [(2, 10, 500)], req_pool_idx=0)
        second = make_req(32, [(4, 20, 600)], req_pool_idx=1)
        batch, fresh_loc = lay_out([first, second], first_slot=700)
        plan = build_plan(batch, fresh_loc, [0.5, 0.25], 1)
        plan.start()
        n = plan.reused_rows.numel()

        cached = torch.zeros(n, NUM_HEADS, HEAD_DIM)
        fresh = torch.zeros(n, NUM_HEADS, HEAD_DIM)
        # Scores 0..23 by index, so the top of each request is its last reused rows.
        fresh += torch.arange(n, dtype=torch.float32)[:, None, None]
        keep = plan.select(cached, fresh)
        first_kept = [r for r in plan.reused_rows[plan.reused].tolist() if r < 16]
        second_kept = [
            r - 16 for r in plan.reused_rows[plan.reused].tolist() if r >= 16
        ]
        self.assertEqual(first_kept, [6, 7, 8, 9])
        self.assertEqual(second_kept, list(range(12, 20)))
        self.assertEqual(plan.lens(), [12, 24])
        self.assertEqual(keep.tolist(), plan.rows.tolist())

        # Second layer: scores falling with the index among the survivors.
        m = plan.reused.numel()
        fresh = torch.zeros(m, NUM_HEADS, HEAD_DIM)
        fresh += (m - torch.arange(m, dtype=torch.float32))[:, None, None]
        before = plan.rows.clone()
        keep = plan.select(torch.zeros_like(fresh), fresh)
        kept = plan.reused_rows[plan.reused].tolist()
        self.assertEqual([r for r in kept if r < 16], [6, 7])
        self.assertEqual([r - 16 for r in kept if r >= 16], [12, 13, 14, 15])
        self.assertEqual(before[keep].tolist(), plan.rows.tolist())
        fresh_rows = set(plan.fresh_rows.tolist())
        self.assertTrue(fresh_rows.issubset(set(plan.rows.tolist())))
        self.assertEqual(plan.rows.tolist(), sorted(plan.rows.tolist()))

    def test_a_run_that_is_not_our_copy_is_refused(self):
        req = make_req(32, [(4, 20, 500)], ours=[False])
        batch, fresh_loc = lay_out([req])
        with self.assertRaises(AssertionError):
            build_plan(batch, fresh_loc, [0.25], 1)

    def test_the_probe_starts_past_the_exact_prefix(self):
        # [0, 12) exact, [20, 36) a scanned run; a plain request beside it.
        chained = make_req(40, [(0, 12, 100), (20, 36, 500)], exact=12)
        plain = make_plain_req(30, 700, 25, req_pool_idx=1)
        batch, fresh_loc = lay_out([chained, plain], first_slot=800)
        plan = build_plan(batch, fresh_loc, [0.25], 1)
        self.assertEqual(plan.probe_starts, [12, 25])
        self.assertEqual(plan.probe_lens, [28, 5])
        self.assertEqual(plan.keep_counts, [[4, 0]])
        self.assertEqual(plan.reused_rows.tolist(), list(range(8, 24)))


class TestForward(unittest.TestCase):
    def assert_matches_full_prefill(self, sc):
        for i, req in enumerate(sc.reqs):
            keys, values, out = sc.refs[i]
            start = req.sub_context_probe_start()
            for p in range(start, len(req.fill_ids)):
                slot = sc.slot(req, p)
                for layer in range(NUM_LAYERS):
                    torch.testing.assert_close(
                        sc.kv.k_buffer[layer][slot], keys[layer, p], rtol=0, atol=1e-10
                    )
                    torch.testing.assert_close(
                        sc.kv.v_buffer[layer][slot], values[layer, p], rtol=0, atol=1e-10
                    )
        self.assertEqual(sc.fb.extend_seq_lens_cpu, sc.plan.lens())
        row = 0
        for i, req in enumerate(sc.reqs):
            n = sc.plan.lens()[i]
            start = req.sub_context_probe_start()
            torch.testing.assert_close(
                sc.out[row : row + n],
                sc.refs[i][2][start : start + n],
                rtol=0,
                atol=1e-10,
            )
            row += n

    def test_ratio_one_at_layer_one_is_a_full_prefill(self):
        req = make_req(40, [(0, 6, 100), (10, 24, 500), (28, 36, 530)], exact=6)
        sc = Scenario([req], [1.0], 1)
        self.assertEqual(sc.plan.lens(), [34])
        self.assert_matches_full_prefill(sc)

    def test_ratio_one_at_layer_zero_is_a_full_prefill(self):
        req = make_req(40, [(10, 24, 500), (28, 36, 530)])
        sc = Scenario([req], [1.0], 0)
        self.assert_matches_full_prefill(sc)

    def test_ratio_one_twice_is_a_full_prefill_with_a_plain_request_beside(self):
        chained = make_req(40, [(0, 6, 100), (10, 24, 500)], exact=6)
        plain = make_plain_req(30, 300, 25, req_pool_idx=1, ids=range(101, 131))
        sc = Scenario([chained, plain], [1.0, 1.0], 1)
        self.assert_matches_full_prefill(sc)

    def test_dropped_tokens_keep_their_cached_kv_and_running_ones_are_rewritten(self):
        req = make_req(48, [(0, 4, 100), (8, 24, 500), (30, 44, 530)], exact=4)
        sc = Scenario([req], [0.5, 0.25], 1)
        reused = [p for s, e, _ in req.sub_context_layout[1:] for p in range(s, e)]
        for p in reused:
            slot = sc.slot(req, p)
            for layer in range(NUM_LAYERS):
                held = sc.kv.k_buffer[layer][slot]
                cached = sc.stale_k[(req.rid, p, layer)]
                if (req.rid, p) in sc.running[layer]:
                    if layer > 0:
                        self.assertFalse(torch.equal(held, cached), (p, layer))
                else:
                    self.assertTrue(torch.equal(held, cached), (p, layer))
        # Every fresh slot is written on every layer.
        for p in req.sub_context_fresh_positions():
            for layer in range(NUM_LAYERS):
                self.assertFalse(
                    bool(torch.isnan(sc.kv.k_buffer[layer][sc.slot(req, p)]).any())
                )
        self.assertFalse(bool(torch.isnan(sc.out).any()))

    def test_each_scored_layer_picks_by_its_own_deviation(self):
        req = make_req(48, [(0, 4, 100), (8, 24, 500), (30, 44, 530)], exact=4)
        sc = Scenario([req], [0.5, 0.25], 1)
        reused = [p for s, e, _ in req.sub_context_layout[1:] for p in range(s, e)]
        first = sorted(reused, key=lambda p: -stale(p, 1))[:15]
        second = sorted(first, key=lambda p: -stale(p, 2))[:7]
        self.assertEqual({p for _rid, p in sc.running[2]}, set(first))
        self.assertEqual({p for _rid, p in sc.running[3]}, set(second))
        self.assertEqual({p for _rid, p in sc.running[4]}, set(second))
        # The layers both scored layers ran on all probe rows match the full prefill.
        keys, _values, _out = sc.refs[0]
        for p in first:
            for layer in (0, 1, 2):
                torch.testing.assert_close(
                    sc.kv.k_buffer[layer][sc.slot(req, p)],
                    keys[layer, p],
                    rtol=0,
                    atol=1e-10,
                )

    def test_logprob_starts_follow_the_rows_left_after_the_cuts(self):
        # The plain request returns logprobs for its last 3 computed tokens, the sparse
        # one for none (start = its computed-token count).
        chained = make_req(40, [(0, 6, 100), (10, 24, 500)], exact=6)
        plain = make_plain_req(30, 300, 25, req_pool_idx=1, ids=range(101, 131))
        computed = [len(chained.sub_context_fresh_positions()), 5]
        with_lp = Scenario([chained, plain], [0.5, 0.2], 1, logprob_starts=[computed[0], 2])
        without = Scenario([chained, plain], [0.5, 0.2], 1)
        lens = with_lp.plan.lens()
        # The sparse request keeps reused rows, so its rows outnumber its computed tokens.
        self.assertGreater(lens[0], computed[0])
        self.assertEqual(with_lp.fb.extend_logprob_start_lens_cpu, [lens[0], lens[1] - 3])
        # The plain request's last 3 rows are its last 3 positions.
        end = lens[0] + lens[1]
        self.assertEqual(with_lp.fb.positions[end - 3 : end].tolist(), [27, 28, 29])
        # Asking for logprobs changes nothing the layers compute.
        self.assertTrue(torch.equal(with_lp.out, without.out))

    def test_the_last_row_of_each_request_is_its_last_position(self):
        chained = make_req(40, [(0, 6, 100), (10, 24, 500)], exact=6)
        plain = make_plain_req(30, 300, 25, req_pool_idx=1, ids=range(101, 131))
        sc = Scenario([chained, plain], [0.5, 0.2], 1)
        cursor = 0
        for i, req in enumerate(sc.reqs):
            cursor += sc.plan.lens()[i]
            self.assertEqual(int(sc.fb.positions[cursor - 1]), len(req.fill_ids) - 1)
        self.assertEqual(sc.fb.positions.numel(), sum(sc.plan.lens()))


def tail(n, last_only=False):
    return mock.patch.multiple(
        subctx_config, TOPK_TAIL_TOKENS=n, TOPK_TAIL_LAST_ONLY=last_only
    )


class TestTail(unittest.TestCase):
    def test_forced_rows_are_the_last_of_each_contiguous_run(self):
        # [4, 20) and [20, 28) touch: one run of 24 reused positions; [40, 50) another.
        req = make_req(60, [(4, 20, 500), (20, 28, 516), (40, 50, 600)])
        self.assertEqual(req.sub_context_forced_rows(), [])
        with tail(3):
            self.assertEqual(req.sub_context_forced_rows(), [21, 22, 23, 31, 32, 33])
            self.assertEqual(req.sub_context_topk_counts([0.25]), [8 + 6])
        with tail(3, last_only=True):
            self.assertEqual(req.sub_context_forced_rows(), [31, 32, 33])
        with tail(30):
            self.assertEqual(req.sub_context_forced_rows(), list(range(34)))
            self.assertEqual(req.sub_context_topk_counts([0.25]), [34])

    def test_the_exact_prefix_run_is_never_forced(self):
        req = make_req(40, [(0, 12, 100), (20, 36, 500)], exact=12)
        with tail(4):
            self.assertEqual(req.sub_context_forced_rows(), [12, 13, 14, 15])

    def test_forced_rows_are_kept_whatever_their_score_and_recorded(self):
        first = make_req(16, [(2, 10, 500)], req_pool_idx=0)
        second = make_req(32, [(4, 12, 600), (14, 22, 620)], req_pool_idx=1)
        batch, fresh_loc = lay_out([first, second], first_slot=700)
        with tail(2):
            plan = build_plan(batch, fresh_loc, [0.25], 1, record_reqs=True)
        self.assertEqual(plan.keep_counts, [[2 + 2, 4 + 4]])
        plan.start()
        n = plan.reused_rows.numel()
        # Scores fall with the index: each request's first reused rows score highest.
        fresh = (n - torch.arange(n, dtype=torch.float32))[:, None, None]
        fresh = fresh.expand(n, NUM_HEADS, HEAD_DIM).clone()
        plan.select(torch.zeros(n, NUM_HEADS, HEAD_DIM), fresh)
        plan.record_recomputed()
        self.assertEqual(first.subctx_kv_dev_recomputed, [2, 3, 8, 9])
        self.assertEqual(second.subctx_kv_dev_recomputed, [4, 5, 6, 7, 10, 11, 20, 21])

    def test_forced_rows_run_every_layer_through_the_forward(self):
        req = make_req(48, [(0, 4, 100), (8, 24, 500), (30, 44, 530)], exact=4)
        with tail(3):
            sc = Scenario([req], [0.25], 1, record_reqs=True)
        last = {p for _rid, p in sc.running[NUM_LAYERS - 1]}
        self.assertTrue({21, 22, 23, 41, 42, 43} <= last)
        self.assertEqual(len(last), int(30 * 0.25) + 6)
        self.assertEqual(req.subctx_kv_dev_recomputed, sorted(last))
        for p in (21, 41):
            for layer in range(2, NUM_LAYERS):
                self.assertFalse(
                    torch.equal(
                        sc.kv.k_buffer[layer][sc.slot(req, p)],
                        sc.stale_k[(req.rid, p, layer)],
                    )
                )


def attn(spec, layers=None):
    """SGLANG_SUBCTX_TOPK_SCORE=spec, SGLANG_SUBCTX_ATTN_LAYERS=layers."""
    readers = re.fullmatch(r"attn([1-9][0-9]*)?", spec).group(1)
    return mock.patch.multiple(
        subctx_config,
        TOPK_SCORE=spec,
        ATTN_READERS=int(readers or 0),
        _attn_layers=re.fullmatch(r"([0-9]+)-([0-9]+)", layers) if layers else None,
    )


def attn_batch():
    """Two chained requests: reused runs past an exact prefix, computed rows between."""
    return [
        make_req(48, [(0, 4, 100), (8, 24, 500), (30, 44, 530)], exact=4),
        make_req(
            40, [(6, 18, 300), (22, 34, 330)], req_pool_idx=1, ids=range(101, 141)
        ),
    ]


class TestAttnScore(unittest.TestCase):
    def expected(self, layers, readers):
        """Per (rid, reused position): the score from the toy's own attention in a
        prefill that keeps no reused row past layer 1."""
        sc = Scenario(attn_batch(), [0.0], 1, record_att=True)
        want = {}
        for layer in layers:
            for b, qp, att in sc.model.att_log[layer]:
                req = sc.reqs[b]
                take = att[:, -readers:] if readers else att
                norm = take.mean(0).square().sum(0).sqrt()
                for p in req.sub_context_reused_positions():
                    key = (req.rid, p)
                    want[key] = want.get(key, 0.0) + float(norm[p]) / len(layers)
        return want

    def got(self, sc):
        plan = sc.plan
        return {
            sc.position_of(int(row)): float(plan.external_score[j])
            for j, row in enumerate(plan.reused_rows)
        }

    def check_score(self, spec, layers, readers):
        with attn(spec, layers):
            sc = Scenario(attn_batch(), [0.25], 1)
        want = self.expected(
            range(int(layers.split("-")[0]), int(layers.split("-")[1]) + 1), readers
        )
        got = self.got(sc)
        self.assertEqual(set(got), set(want))
        # The score is stored in fp32.
        for key in want:
            self.assertTrue(math.isclose(got[key], want[key], rel_tol=1e-6), key)
        self.assertTrue(any(v > 0 for v in got.values()))
        return sc

    def test_score_is_the_attention_of_every_computed_row(self):
        self.check_score("attn", "2-3", 0)

    def test_score_is_the_attention_of_the_last_computed_rows(self):
        self.check_score("attn3", "3-3", 3)

    def test_the_top_scorers_are_recomputed_and_the_first_pass_leaves_nothing(self):
        with attn("attn", "2-3"):
            sc = Scenario(attn_batch(), [0.25], 1)
        got = self.got(sc)
        last = sc.running[NUM_LAYERS - 1]
        for req, keep in zip(sc.reqs, sc.plan.keep_counts[0]):
            mine = sorted(
                (k for k in got if k[0] == req.rid), key=lambda k: -got[k]
            )
            self.assertEqual({k for k in last if k[0] == req.rid}, set(mine[:keep]))
        handed = Scenario(
            attn_batch(), [0.25], 1, external_score=sc.plan.external_score.clone()
        )
        self.assertEqual(handed.running[NUM_LAYERS - 1], last)
        for layer in range(NUM_LAYERS):
            torch.testing.assert_close(
                sc.kv.k_buffer[layer], handed.kv.k_buffer[layer], rtol=0, atol=0,
                equal_nan=True,
            )
            torch.testing.assert_close(
                sc.kv.v_buffer[layer], handed.kv.v_buffer[layer], rtol=0, atol=0,
                equal_nan=True,
            )
        torch.testing.assert_close(sc.out, handed.out, rtol=0, atol=0)
        self.assertEqual(sc.fb.positions.tolist(), handed.fb.positions.tolist())

    def test_ratio_one_is_a_full_prefill(self):
        with attn("attn"):
            sc = Scenario(attn_batch(), [1.0], 1)
        TestForward.assert_matches_full_prefill(self, sc)

    def test_default_layers_sit_at_infoflowkv_depth(self):
        self.assertEqual(list(subctx_config.attn_score_layers(48)), [26, 27, 28, 29, 30])
        self.assertEqual(list(subctx_config.attn_score_layers(40)), [22, 23, 24, 25])
        self.assertEqual(list(subctx_config.attn_score_layers(36)), [20, 21, 22, 23])


REC_LAYERS = [2, 3]


class QCapture:
    """Takes the queries ``ToyModel.layer`` hands to ``subctx_attn_score``."""

    def __init__(self):
        self.q = {}

    def add(self, layer, q, _scaling):
        self.q[layer] = q.clone()


def full_pass(model, ids):
    """A prefill of ``ids`` from position 0, slot p at position p: the KV pool, each
    layer's queries, and each layer's attention."""
    n = len(ids)
    pool = FakeKVPool()
    r2t = FakeReqToTokenPool()
    r2t.req_to_token[0, :n] = torch.arange(n)
    cap = QCapture()
    model.att_log = {}
    fb = SimpleNamespace(
        token_to_kv_pool=pool,
        req_to_token_pool=r2t,
        out_cache_loc=torch.arange(n),
        positions=torch.arange(n),
        extend_seq_lens_cpu=[n],
        seq_lens_cpu=[n],
        req_pool_indices=torch.tensor([0]),
        residual=None,
        subctx_attn_score=cap,
    )
    init_attn_metadata(fb)
    model.forward_split_prefill(torch.tensor(ids), torch.arange(n), fb, (0, NUM_LAYERS))
    return pool, cap.q, model.att_log


def make_record(pool=None, lanes=2, readers=8):
    rec = AttnRecord(
        num_slots=NUM_SLOTS,
        num_req_slots=4,
        layers=REC_LAYERS,
        heads=NUM_HEADS,
        head_dim=HEAD_DIM,
        lanes=lanes,
        readers=readers,
        key_buffer=(pool or FakeKVPool()).get_key_buffer,
        dtype=DTYPE,
        device="cpu",
    )
    rec.scaling = {layer: HEAD_DIM**-0.5 for layer in REC_LAYERS}
    return rec


def decode_batch(rows, positions, slots):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: True),
        req_pool_indices=torch.tensor(rows),
        positions=torch.tensor(positions),
        out_cache_loc=torch.tensor(slots),
    )


def decoded_req(prompt, n_out, req_pool_idx=0):
    """A request with a ``prompt``-token prompt that has sampled ``n_out`` tokens."""
    req = make_req(prompt, [], req_pool_idx=req_pool_idx)
    req.sub_context_layout = None
    req.output_ids = list(range(200, 200 + n_out))
    return req


class TestAttnRecord(unittest.TestCase):
    PROMPT, N_OUT = 20, 7
    ROW = 2

    def slot(self, p):
        """The KV slot of position ``p``: reversed, 300 on."""
        return 300 + self.PROMPT + self.N_OUT - 2 - p

    def run_request(self, preset=None, readers=8):
        """Prefill, decode N_OUT - 1 fed tokens and finish one request, in
        req_to_token row ROW with position p in ``slot(p)``; ``preset``: position ->
        score its slot already holds."""
        model = ToyModel(3)
        ids = list(range(1, self.PROMPT + self.N_OUT))
        pool, q, att = full_pass(model, ids)
        slots = torch.tensor([self.slot(p) for p in range(len(ids))])
        moved = FakeKVPool()
        for layer in range(NUM_LAYERS):
            moved.k_buffer[layer][slots] = pool.k_buffer[layer][: len(ids)]
        rec = make_record(moved, readers=readers)
        for p, value in (preset or {}).items():
            rec.slot_score[self.slot(p)] = value
        req = decoded_req(self.PROMPT, self.N_OUT, req_pool_idx=self.ROW)
        rec.start([req])
        for j in range(self.N_OUT - 1):
            p = self.PROMPT + j
            fb = decode_batch([self.ROW], [p], [self.slot(p)])
            for layer in REC_LAYERS:
                rec.write_queries(layer, q[layer][p : p + 1], fb)
        req.finished_reason = FINISH_LENGTH(self.N_OUT)
        r2t = FakeReqToTokenPool().req_to_token
        r2t[self.ROW, : len(ids)] = slots
        rec.finish(req, r2t)
        return rec, att, req

    def score_at(self, rec, positions):
        return rec.slot_score[torch.tensor([self.slot(p) for p in positions])]

    def expected(self, att, readers):
        n = min(readers, self.N_OUT - 1)
        rows = slice(self.PROMPT, self.PROMPT + n)
        want = torch.zeros(self.PROMPT, dtype=DTYPE)
        for layer in REC_LAYERS:
            (_b, _qp, a), = att[layer]
            want += a[:, rows, : self.PROMPT].mean(0).square().sum(0).sqrt() / len(
                REC_LAYERS
            )
        return want

    def test_score_is_the_attention_of_the_decoded_rows(self):
        for readers in (8, 3):
            rec, att, req = self.run_request(readers=readers)
            want = self.expected(att, readers)
            got = self.score_at(rec, range(self.PROMPT)).double()
            torch.testing.assert_close(got, want, rtol=1e-6, atol=0)
            self.assertTrue(bool((got > 0).all()))
            # The reply's own slots, and every other slot, wait for a later reply.
            self.assertEqual(int(rec.slot_score.isnan().sum()), NUM_SLOTS - self.PROMPT)
            self.assertEqual(req.attn_record_lane, -1)
            self.assertEqual(sorted(rec.free_lanes), [0, 1])

    def test_slots_a_reply_already_read_keep_their_score(self):
        rec, att, _req = self.run_request(preset={0: 7.0, 5: 3.0})
        want = self.expected(att, 8)
        self.assertEqual(self.score_at(rec, [0, 5]).tolist(), [7.0, 3.0])
        for p in (1, 4, 6, self.PROMPT - 1):
            got = float(self.score_at(rec, [p])[0])
            self.assertTrue(math.isclose(got, float(want[p]), rel_tol=1e-6))

    def test_a_decode_stores_only_recorded_rows_and_marks_its_slots_unread(self):
        rec = make_record(lanes=2, readers=4)
        a, b, c, d = (decoded_req(10, 1, req_pool_idx=i) for i in range(4))
        rec.start([a, c, d])  # lanes 0, 1; d finds none
        self.assertEqual((a.attn_record_lane, c.attn_record_lane, d.attn_record_lane), (0, 1, -3))
        self.assertEqual(rec.no_lane, 1)
        rec.slot_score[:] = 1.0
        q = torch.arange(1, 5, dtype=DTYPE)[:, None, None].expand(4, NUM_HEADS, HEAD_DIM)
        # a: index 1; b: never started (no lane); c: index 4 = readers; d: no lane.
        fb = decode_batch([0, 1, 2, 3], [11, 13, 14, 12], [50, 51, 52, 53])
        rec.write_queries(REC_LAYERS[0], q, fb)
        lanes = rec.queries[:2]
        self.assertTrue(bool((lanes[0, 1, 0] == 1).all()))
        self.assertEqual(int((lanes != 0).sum()), NUM_HEADS * HEAD_DIM)
        self.assertTrue(bool(rec.slot_score[50:54].isnan().all()))
        self.assertEqual(int(rec.slot_score.isnan().sum()), 4)
        # A padded row (slot 0) of a recorded request stores nothing.
        rec.queries.zero_()
        rec.write_queries(REC_LAYERS[1], q[:1], decode_batch([0], [12], [0]))
        self.assertEqual(int((rec.queries[:2] != 0).sum()), 0)
        # A later score layer leaves the slots alone.
        rec.slot_score[:] = 1.0
        rec.write_queries(REC_LAYERS[1], q[:1], decode_batch([0], [12], [60]))
        self.assertEqual(float(rec.slot_score[60]), 1.0)
        self.assertTrue(bool((rec.queries[0, 2, 1] == 1).all()))

    def test_lanes_come_back_and_a_retracted_request_records_nothing(self):
        rec = make_record(lanes=1)
        r2t = FakeReqToTokenPool().req_to_token
        a, b = decoded_req(10, 3, 0), decoded_req(10, 1, 1)
        rec.start([a])
        self.assertEqual(a.attn_record_lane, 0)
        rec.finish(a, r2t)  # not finished: retracted
        self.assertEqual((a.attn_record_lane, rec.free_lanes), (-2, [0]))
        self.assertEqual(int(rec.lane_of[0]), -1)
        a.fill_ids = a.origin_input_ids + a.output_ids  # its prefill again
        rec.start([a])
        self.assertEqual((a.attn_record_lane, int(rec.lane_of[0])), (-2, -1))
        rec.start([b])
        self.assertEqual(b.attn_record_lane, 0)
        a.finished_reason = FINISH_LENGTH(3)
        rec.finish(a, r2t)
        self.assertEqual((a.attn_record_lane, rec.free_lanes), (-2, []))
        b.finished_reason = FINISH_LENGTH(1)
        rec.finish(b, r2t)  # one sampled token: no reader
        self.assertTrue(bool(rec.slot_score.isnan().all()))
        self.assertEqual((b.attn_record_lane, rec.free_lanes), (-1, [0]))
        c = decoded_req(10, 1, 2)
        rec.start([c])
        self.assertEqual(c.attn_record_lane, 0)

    def test_a_request_without_a_lane_that_is_retracted_never_records(self):
        rec = make_record(lanes=1)
        r2t = FakeReqToTokenPool().req_to_token
        holder, victim = decoded_req(10, 3, 0), decoded_req(10, 3, 1)
        rec.start([holder, victim])
        self.assertEqual((victim.attn_record_lane, rec.no_lane), (-3, 1))
        rec.start([victim])  # its next chunk: still none, counted once
        self.assertEqual(rec.no_lane, 1)
        rec.finish(victim, r2t)  # retracted
        self.assertEqual(victim.attn_record_lane, -2)
        holder.finished_reason = FINISH_LENGTH(3)
        rec.finish(holder, r2t)
        self.assertEqual((rec.free_lanes, int(rec.lane_of[0])), ([0], -1))
        victim.fill_ids = victim.origin_input_ids + victim.output_ids  # its prefill again
        rec.start([victim])
        self.assertEqual((victim.attn_record_lane, rec.free_lanes), (-2, [0]))
        self.assertEqual(int(rec.lane_of[1]), -1)

    def test_a_waiting_request_that_gets_a_lane_leaves_the_count(self):
        rec = make_record(lanes=1)
        holder, waiter = decoded_req(10, 3, 0), decoded_req(10, 3, 1)
        rec.start([holder, waiter])
        self.assertEqual(rec.no_lane, 1)
        holder.finished_reason = FINISH_LENGTH(3)
        rec.finish(holder, FakeReqToTokenPool().req_to_token)
        rec.start([waiter])  # its next chunk
        self.assertEqual((waiter.attn_record_lane, rec.no_lane, int(rec.lane_of[1])), (0, 0, 0))

    def test_fresh_slots_are_unread_from_their_allocation(self):
        from sglang.srt.mem_cache.common import alloc_token_slots

        rec = make_record()
        rec.slot_score[:] = 1.0
        nxt = iter([torch.arange(40, 44), torch.arange(60, 63)])
        tree_cache = SimpleNamespace(
            is_chunk_cache=lambda: True,
            token_to_kv_pool_allocator=SimpleNamespace(alloc=lambda n: next(nxt)),
            attn_record=rec,
        )
        alloc_token_slots(tree_cache, 4)
        Req._alloc_sub_context_slots(tree_cache, 3)
        self.assertEqual(
            rec.slot_score.isnan().nonzero().flatten().tolist(), [40, 41, 42, 43, 60, 61, 62]
        )

    def test_both_copy_paths_get_unread_slots(self):
        rec = make_record()
        rec.slot_score[:] = 1.0
        nxt = iter([torch.arange(40, 44), torch.arange(60, 63)])
        rotator = SimpleNamespace(
            can_rotate=lambda delta: True,
            rotate_into=lambda dst, src, delta: None,
            copy_into=lambda dst, src: None,
        )
        tree_cache = SimpleNamespace(
            token_to_kv_pool_allocator=SimpleNamespace(alloc=lambda n: next(nxt)),
            kv_rotator=rotator,
            attn_record=rec,
        )
        req = decoded_req(10, 0)
        req.sub_context_rotated_slots = None
        req._copy_sub_context_run(tree_cache, torch.arange(4), 0)
        req._copy_sub_context_run(tree_cache, torch.arange(3), 5)
        self.assertEqual(
            rec.slot_score.isnan().nonzero().flatten().tolist(), [40, 41, 42, 43, 60, 61, 62]
        )

    def test_a_document_block_and_a_one_token_request_get_no_lane(self):
        rec = make_record(lanes=2)
        doc, one, two = (decoded_req(10, 0, i) for i in range(3))
        doc.doc_block = True
        one.sampling_params.max_new_tokens = 1
        two.sampling_params.max_new_tokens = 2
        rec.lane_of[:] = 1  # rows a request held before
        rec.start([doc, one, two])
        self.assertEqual(
            [r.attn_record_lane for r in (doc, one, two)], [-1, -1, 0]
        )
        self.assertEqual(rec.lane_of[:3].tolist(), [-1, -1, 0])
        self.assertEqual((rec.no_lane, rec.free_lanes), (0, [1]))

    def test_the_attention_hooks_store_a_decode_only(self):
        from sglang.srt.layers.radix_attention import RadixAttention

        model = torch.nn.ModuleList(
            RadixAttention(NUM_HEADS, HEAD_DIM, 0.5, NUM_HEADS, layer_id=i)
            for i in range(NUM_LAYERS)
        )
        rec = make_record(lanes=1, readers=4)
        hooks = rec.attach(model)
        self.assertEqual(len(hooks), len(REC_LAYERS))
        self.assertEqual(rec.scaling, {layer: 0.5 for layer in REC_LAYERS})
        req = decoded_req(10, 3, 1)
        rec.start([req])
        backend = SimpleNamespace(forward=lambda q, *_a, **_k: torch.zeros_like(q))
        q = torch.arange(1, 1 + NUM_HEADS * HEAD_DIM, dtype=DTYPE)[None]
        kv = torch.zeros(1, NUM_HEADS * HEAD_DIM, dtype=DTYPE)
        extend = SimpleNamespace(
            forward_mode=SimpleNamespace(is_decode=lambda: False, is_extend=lambda: False),
            attn_backend=backend,
        )
        rec.slot_score[:] = 1.0
        model[REC_LAYERS[0]](q, kv, kv, extend)
        self.assertEqual(int((rec.queries != 0).sum()), 0)
        fb = decode_batch([1], [11], [40])
        fb.forward_mode.is_extend = lambda: False
        fb.attn_backend = backend
        model[REC_LAYERS[0]](q, kv, kv, fb)  # positional forward_batch
        model[REC_LAYERS[1]](q, kv, kv, forward_batch=fb)
        model[1](q, kv, kv, fb)  # not a score layer
        want = q.reshape(NUM_HEADS, HEAD_DIM)
        for k in range(len(REC_LAYERS)):
            torch.testing.assert_close(rec.queries[0, 1, k], want, rtol=0, atol=0)
        self.assertEqual(int((rec.queries != 0).sum()), 2 * NUM_HEADS * HEAD_DIM)
        self.assertEqual(rec.slot_score.isnan().nonzero().flatten().tolist(), [40])

    def record_batch(self, rec):
        """``attn_batch`` with each copied run's source slots, 700 on, scored in rec."""
        reqs = attn_batch()
        src0 = 700
        for req in reqs:
            sources = []
            for start, end, _slots in req.sub_context_layout:
                if start < req.sub_context_exact_len:
                    sources.append(None)
                    continue
                sources.append(torch.arange(src0, src0 + end - start))
                src0 += end - start
            req.sub_context_layout_sources = sources
        g = torch.Generator().manual_seed(5)
        rec.slot_score[700:src0] = torch.rand(src0 - 700, generator=g, dtype=torch.float32)
        rec.slot_score[703] = float("nan")
        rec.slot_score[730] = float("nan")
        return reqs

    def test_the_plan_ranks_each_reused_row_by_its_source_slot(self):
        rec = make_record()
        reqs = self.record_batch(rec)
        sc_batch, out_cache_loc = lay_out(reqs)
        sc_batch.tree_cache = SimpleNamespace(attn_record=rec)
        plan = build_plan(sc_batch, out_cache_loc, [0.25], 1)
        # Sources were numbered in layout order, 700 on, as the reused rows are.
        want = torch.nan_to_num(rec.slot_score[700:754], nan=0.0)
        torch.testing.assert_close(plan.recorded_score, want, rtol=0, atol=0)
        self.assertEqual(len(plan.recorded_score), len(plan.reused_rows))
        self.assertEqual([r.attn_record_sources for r in reqs], [30, 24])
        self.assertEqual([int(r.attn_record_unread) for r in reqs], [1, 1])

    def test_the_prefill_runs_no_first_pass_and_equals_a_handed_score(self):
        rec = make_record()
        with mock.patch.multiple(
            subctx_config, TOPK_SCORE="attn-dec", ATTN_DECODE=True
        ), mock.patch.object(
            FakeRunner, "_subctx_attn_score", side_effect=AssertionError("first pass")
        ):
            sc = Scenario(
                self.record_batch(rec), [0.25], 1,
                tree_cache=SimpleNamespace(attn_record=rec),
            )
        self.assertIs(sc.plan.external_score, sc.plan.recorded_score)
        handed = Scenario(
            self.record_batch(make_record()), [0.25], 1,
            external_score=sc.plan.recorded_score.clone(),
        )
        self.assertEqual(sc.running[NUM_LAYERS - 1], handed.running[NUM_LAYERS - 1])
        for layer in range(NUM_LAYERS):
            torch.testing.assert_close(
                sc.kv.k_buffer[layer], handed.kv.k_buffer[layer], rtol=0, atol=0,
                equal_nan=True,
            )
        torch.testing.assert_close(sc.out, handed.out, rtol=0, atol=0)
        score = sc.plan.recorded_score
        last = sc.running[NUM_LAYERS - 1]
        for i, (req, keep) in enumerate(zip(sc.reqs, sc.plan.keep_counts[0])):
            lo, hi = sc.plan.reused_ptr[i], sc.plan.reused_ptr[i + 1]
            pos = [sc.position_of(int(r)) for r in sc.plan.reused_rows[lo:hi]]
            top = sorted(range(hi - lo), key=lambda j: -float(score[lo + j]))[:keep]
            self.assertEqual({k for k in last if k[0] == req.rid}, {pos[j] for j in top})


READERS = [7, 9, 11, 13, 15]


def probe_batch(readers=READERS):
    """``attn_batch`` with ``readers`` as the first request's attn_readers."""
    reqs = attn_batch()
    reqs[0].attn_readers = list(readers)
    return reqs


def appended_batch(readers=READERS):
    """``attn_batch`` with ``readers`` appended to the first prompt, computed there."""
    reqs = attn_batch()
    ids = reqs[0].fill_ids + list(readers)
    reqs[0] = make_req(
        len(ids), [(0, 4, 100), (8, 24, 500), (30, 44, 530)], exact=4, ids=ids
    )
    return reqs


class TestProbeReaders(unittest.TestCase):
    def scores(self, sc, rid):
        return {
            p: v for (r, p), v in TestAttnScore.got(None, sc).items() if r == rid
        }

    def assert_scores_close(self, got, want):
        self.assertEqual(set(got), set(want))
        for p in want:
            self.assertTrue(math.isclose(got[p], want[p], rel_tol=1e-6), p)
        self.assertTrue(any(v > 0 for v in got.values()))

    def test_probe_rows_read_as_the_same_tokens_computed_after_the_prompt(self):
        for spec, last in (("attn", len(READERS)), ("attn3", 3)):
            with attn(spec, "2-3"):
                probed = Scenario(probe_batch(), [0.25], 1)
                plain = Scenario(attn_batch(), [0.25], 1)
            with attn(f"attn{last}", "2-3"):
                appended = Scenario(appended_batch(), [0.25], 1)
            self.assert_scores_close(
                self.scores(probed, "r0"), self.scores(appended, "r0")
            )
            # The request without readers is read by its computed rows.
            self.assert_scores_close(
                self.scores(probed, "r1"), self.scores(plain, "r1")
            )

    def test_the_probe_leaves_its_slots_only_and_nothing_else_differs_from_a_handed_score(
        self,
    ):
        with attn("attn", "2-3"):
            sc = Scenario(probe_batch(), [0.25], 1)
        self.assertEqual(sc.allocator.allocs, [len(READERS)])
        # Left to the scheduler (``process_batch_result``).
        self.assertEqual(sc.allocator.frees, [])
        self.assertEqual(
            sc.plan.probe_slots.tolist(),
            list(range(PROBE_SLOT0, PROBE_SLOT0 + len(READERS))),
        )
        handed = Scenario(
            attn_batch(), [0.25], 1, external_score=sc.plan.external_score.clone()
        )
        self.assertEqual(handed.running[NUM_LAYERS - 1], sc.running[NUM_LAYERS - 1])
        for layer in range(NUM_LAYERS):
            for buf in ("k_buffer", "v_buffer"):
                torch.testing.assert_close(
                    getattr(sc.kv, buf)[layer][:PROBE_SLOT0],
                    getattr(handed.kv, buf)[layer][:PROBE_SLOT0],
                    rtol=0,
                    atol=0,
                    equal_nan=True,
                )
        torch.testing.assert_close(sc.out, handed.out, rtol=0, atol=0)
        self.assertEqual(sc.fb.positions.tolist(), handed.fb.positions.tolist())
        self.assertEqual(sc.fb.input_ids.tolist(), handed.fb.input_ids.tolist())
        self.assertEqual(sc.fb.seq_lens_cpu.tolist(), handed.fb.seq_lens_cpu.tolist())
        for req in sc.reqs:
            # The whole line: the probe writes nothing past the request's end either.
            rows = [
                s.batch.req_to_token_pool.req_to_token[req.req_pool_idx].tolist()
                for s in (sc, handed)
            ]
            self.assertEqual(rows[0], rows[1])

    def test_the_scheduler_frees_the_slots_after_the_prefill_is_processed(self):
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.utils import GenerationBatchResult

        order = []
        me = SimpleNamespace(
            is_generation=True,
            process_batch_result_prefill=lambda b, r: order.append("prefill"),
            token_to_kv_pool_allocator=SimpleNamespace(
                free=lambda s: order.append(s.tolist())
            ),
            log_batch_result_stats=lambda b, r: None,
            _maybe_clear_mm_inputs=lambda b: None,
            maybe_send_health_check_signal=lambda: None,
        )
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_decode=lambda: False, is_extend=lambda: True
            ),
            is_dllm=lambda: False,
        )
        for slots, want in ((torch.tensor([5, 6]), ["prefill", [5, 6]]), (None, ["prefill"])):
            order.clear()
            result = GenerationBatchResult(subctx_probe_slots=slots)
            Scheduler.process_batch_result(me, batch, result)
            self.assertEqual(order, want)
            self.assertIsNone(result.subctx_probe_slots)

    def test_readers_past_the_last_position_are_cut(self):
        with attn("attn", "2-3"):
            sc = Scenario(probe_batch(list(range(1, 101))), [0.25], 1)
        self.assertEqual(sc.allocator.allocs, [MAX_POS - 48])

    def test_without_room_the_computed_rows_read(self):
        with attn("attn", "2-3"):
            sc = Scenario(probe_batch(), [0.25], 1, allocator=FakeAllocator(room=2))
            plain = Scenario(attn_batch(), [0.25], 1)
        self.assertEqual(sc.allocator.frees, [])
        self.assertIsNone(sc.plan.probe_slots)
        for rid in ("r0", "r1"):
            self.assertEqual(self.scores(sc, rid), self.scores(plain, rid))


class TestKVDevRecord(unittest.TestCase):
    def setUp(self):
        self.pool = FakeKVPool()
        self.pool.start_layer, self.pool.layer_num = 0, NUM_LAYERS
        gen = torch.Generator().manual_seed(0)
        for layer in range(NUM_LAYERS):
            self.pool.k_buffer[layer].normal_(generator=gen)
            self.pool.v_buffer[layer].normal_(generator=gen)
        self.r2t = FakeReqToTokenPool()
        self.tree = SimpleNamespace(
            req_to_token_pool=self.r2t,
            token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: self.pool),
        )

    def finished(self, ids, slot0, pool_idx, n_output=0):
        req = make_plain_req(len(ids) - n_output, slot0, 0, pool_idx, ids=ids[: len(ids) - n_output])
        req.output_ids = list(ids[len(ids) - n_output :]) + [999]
        req.kv_committed_len = len(ids)
        self.r2t.req_to_token[pool_idx, : len(ids)] = torch.arange(slot0, slot0 + len(ids))
        subctx_kv_dev.note_layout([req])
        return req

    def test_reference_then_distance(self):
        out = tempfile.mkdtemp()
        ids = list(range(1, 41))
        with mock.patch.multiple(subctx_config, KV_DEV_OUT=out, KV_DEV_REF=""), \
                mock.patch.object(subctx_kv_dev, "_seq", iter(range(100))):
            subctx_kv_dev.record(self.finished(ids, 0, 0), self.tree)
        ref = torch.load(f"{out}/00000.pt")
        self.assertEqual(ref["ids"], ids)
        self.assertTrue(torch.equal(ref["k"][2], self.pool.k_buffer[2][:40]))

        # A shorter request on other slots: same KV but row 5 of layer 3, ids diverging at 30.
        ids2 = ids[:30] + [77, 78]
        for layer in range(NUM_LAYERS):
            self.pool.k_buffer[layer][100:130] = self.pool.k_buffer[layer][0:30]
            self.pool.v_buffer[layer][100:130] = self.pool.v_buffer[layer][0:30]
        self.pool.k_buffer[3][105] += 0.5
        req = self.finished(ids2, 100, 1, n_output=2)
        with mock.patch.multiple(subctx_config, KV_DEV_OUT=out, KV_DEV_REF=f"{out}/00000.pt"), \
                mock.patch.object(subctx_kv_dev, "_seq", iter(range(1, 100))), \
                mock.patch.object(subctx_kv_dev, "_ref", None):
            subctx_kv_dev.record(req, self.tree)
        rec = torch.load(f"{out}/00001.pt")
        self.assertEqual(rec["match"], 30)
        self.assertEqual(rec["ids"], ids2)
        self.assertEqual(tuple(rec["dk"].shape), (NUM_LAYERS, 30))
        expect = torch.zeros(NUM_LAYERS, 30)
        expect[3, 5] = 0.25 * NUM_HEADS * HEAD_DIM
        torch.testing.assert_close(rec["dk"], expect, rtol=0, atol=1e-6)
        torch.testing.assert_close(rec["dv"], torch.zeros(NUM_LAYERS, 30), rtol=0, atol=0)
        self.assertEqual(rec["reused"], [])
        self.assertEqual(rec["exact"], 0)


if __name__ == "__main__":
    unittest.main()
