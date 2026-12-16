"""The tree walk of a DSpruce verify step (dspruce.vllm_tree._walk) as one Triton kernel (one program): from the
target's token at every node (argmax at T 0, a sample at T > 0; computed outside), a node is accepted iff every node
on its root path (itself included) carries the target's token at its parent; the accepted nodes form one root path
(siblings carry distinct tokens).  Writes
  PATH [n]   node at depth k for k <= a_len, identity after (the KV move and the hidden-state reordering read it),
  VALS [n]   the step's output row: path tokens, then the bonus (the target's token at the last accepted node), -1 after,
  NS [1]     a_len + 1 (int32),   TOKSUM []  += a_len + 1 (running count, int64).
No host sync.  Runs under TRITON_INTERPRET=1 for tests (against _walk).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _tree_walk_kernel(CH, TOKS, PARENT, DEPTH, ANC, PATH, VALS, NS, TOKSUM, POS, ORIG, N: tl.constexpr,
                      NP: tl.constexpr, RESTORE: tl.constexpr):
    # N = 1 + nodes (any size), NP = next power of two >= N: indices past N are masked (never accepted, not stored)
    ri = tl.arange(0, NP)                                       # node index over [root, nodes]
    rk = tl.arange(0, NP)                                       # depth index
    valid = ri < N
    nm = (ri > 0) & valid
    ntok = tl.where(nm, tl.load(TOKS + ri - 1, mask=nm, other=0), -1)
    par = tl.where(nm, tl.load(PARENT + ri - 1, mask=nm, other=-1) + 1, 0)
    dep = tl.where(nm, tl.load(DEPTH + ri - 1, mask=nm, other=0), 0)
    ch = tl.load(CH + ri, mask=valid, other=-1)                 # target's token at each node
    chp = tl.load(CH + par)                                     # ... at each node's parent (par < N)
    match = (ntok == chp) | (ri == 0)
    anc = tl.load(ANC + ri[:, None] * N + ri[None, :], mask=valid[:, None] & valid[None, :], other=0) != 0
    bad = tl.sum((anc & (~match)[None, :]).to(tl.int32), axis=1)
    acc = (bad == 0) & valid
    a_len = tl.sum(acc.to(tl.int32), axis=0) - 1
    # node at depth k on the accepted path: [k, i]
    at = acc[None, :] & (dep[None, :] == rk[:, None])
    node_k = tl.sum(tl.where(at, ri[None, :], 0), axis=1)
    path = tl.where(rk <= a_len, node_k, rk)
    nxt = acc[None, :] & (dep[None, :] == rk[:, None] + 1)     # node at depth k + 1
    nxt_tok = tl.sum(tl.where(nxt, ntok[None, :], 0), axis=1)
    last = tl.sum(tl.where(acc & (dep == a_len), ri, 0), axis=0)
    bonus = tl.load(CH + last)
    vals = tl.where(rk < a_len, nxt_tok, tl.where(rk == a_len, bonus, -1))
    tl.store(PATH + rk, path.to(tl.int64), mask=rk < N)
    tl.store(VALS + rk, vals.to(tl.int64), mask=rk < N)
    tl.store(NS, (a_len + 1).to(tl.int32))
    tl.store(TOKSUM, tl.load(TOKSUM) + (a_len + 1).to(tl.int64))
    if RESTORE:                                                 # the step's positions back to consecutive
        tl.store(POS + ri, tl.load(ORIG + ri, mask=valid, other=0).to(POS.dtype.element_ty), mask=valid)


def vllm_tree_walk(ch, toks, parent, depth, anc_u8, path_out, vals_out, ns_out, toksum, pos=None, orig_pos=None):
    """ch [n] int64 (target's token per node over [root, nodes]); toks / parent / depth [n - 1] int64;
    anc_u8 [n, n] uint8; outputs written in place: path_out [n] int64, vals_out [n] int64, ns_out [1] int32,
    toksum [] int64 (+=); with pos / orig_pos [n]: pos <- orig_pos (the positions restored)."""
    n = anc_u8.shape[0]
    NP = triton.next_power_of_2(n)
    rs = pos is not None
    _tree_walk_kernel[(1,)](ch, toks, parent, depth, anc_u8, path_out, vals_out, ns_out, toksum,
                            pos if rs else toksum, orig_pos if rs else toksum, N=n, NP=NP, RESTORE=rs,
                            num_warps=4 if NP <= 64 else 8)
