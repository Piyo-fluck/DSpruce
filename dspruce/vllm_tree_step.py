"""Two small one-launch steps of a DSpruce verify step in vLLM (vllm_tree), as Triton kernels:

  tree_prep(tree_anc_u8, anc_u8, pos, orig_pos, depth)   (after the KV slot mappings are computed)
      anc <- the drafter's tree mask; orig_pos <- pos[:n]; pos[i] <- pos[0] + depth(i) (root depth 0)   (RoPE)
  KVMover(caches, slot_buffer) ... .move(path, q0)       (after the walk)
      in every target layer, the KV entries of the accepted path (tree order) go to the step's consecutive slots:
      dst row k <- src row path[k] (identity rows skipped).  All layers in one launch: the layers' caches share shape /
      strides / dtype and are addressed from the first one by element offsets; grid = layers x kv heads, each program
      loads all rows of its head before storing (no overlap between programs).
Any n (K = 31: 1 + 64 = 65; indices padded to the next power of two and masked).  Run under TRITON_INTERPRET=1
for tests.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _tree_prep_kernel(TANC, ANC, POS, ORIG, DEPTH, N: tl.constexpr, NP: tl.constexpr):
    ri = tl.arange(0, NP)                                       # NP = next power of two >= N; past N masked
    valid = ri < N
    vm = valid[:, None] & valid[None, :]
    a = tl.load(TANC + ri[:, None] * N + ri[None, :], mask=vm, other=0)
    tl.store(ANC + ri[:, None] * N + ri[None, :], a, mask=vm)
    p = tl.load(POS + ri, mask=valid, other=0)
    p0 = tl.sum(tl.where(ri == 0, p, 0), axis=0)
    tl.store(ORIG + ri, p.to(ORIG.dtype.element_ty), mask=valid)
    dm = (ri > 0) & valid
    dep = tl.where(dm, tl.load(DEPTH + ri - 1, mask=dm, other=0), 0)
    tl.store(POS + ri, (p0 + dep).to(POS.dtype.element_ty), mask=valid)


def tree_prep(tree_anc_u8, anc_u8, pos, orig_pos, depth):
    n = anc_u8.shape[0]
    _tree_prep_kernel[(1,)](tree_anc_u8, anc_u8, pos, orig_pos, depth, N=n, NP=triton.next_power_of_2(n),
                            num_warps=1 if n <= 32 else 4)


@triton.jit(do_not_specialize=["sb", "sh", "so", "BS"])
def _kv_move_kernel(KV0, OFFS, SLOT, PATH, sb, sh, so, BS, N: tl.constexpr, NP: tl.constexpr, F: tl.constexpr):
    lyr = tl.program_id(0)
    hh = tl.program_id(1)
    rn = tl.arange(0, NP)                                       # NP = next power of two >= N; rows past N: identity
    rf = tl.arange(0, F)
    base = KV0 + tl.load(OFFS + lyr)
    valid = rn < N
    p = tl.load(PATH + rn, mask=valid, other=0)
    p = tl.where(valid, p, rn)
    sd = tl.load(SLOT + rn, mask=valid, other=0).to(tl.int64)
    ss = tl.load(SLOT + p, mask=valid, other=0).to(tl.int64)
    src = (ss // BS) * sb + hh * sh + (ss % BS) * so
    dst = (sd // BS) * sb + hh * sh + (sd % BS) * so
    mv = (p != rn)[:, None] & (rf[None, :] >= 0)
    x = tl.load(base + src[:, None] + rf[None, :], mask=mv)
    tl.store(base + dst[:, None] + rf[None, :], x, mask=mv)


class KVMover:
    """One-launch KV move over the target layers' caches [blocks, KVH, BS, 2D] (same shape / strides / dtype) that
    share one slot-mapping buffer.  ok is False otherwise (the caller keeps its per-layer move)."""

    def __init__(self, caches, slot_buffers):
        c0 = caches[0]
        self.ok = all(c.shape == c0.shape and c.stride() == c0.stride() and c.dtype == c0.dtype for c in caches) \
            and len({s.data_ptr() for s in slot_buffers}) == 1 and c0.stride(3) == 1
        if not self.ok:
            return
        es = c0.element_size()
        diffs = [c.data_ptr() - c0.data_ptr() for c in caches]
        self.ok = all(dd % es == 0 for dd in diffs)
        if not self.ok:
            return
        self.c0, self.slots = c0, slot_buffers[0]
        self.offs = torch.tensor([dd // es for dd in diffs], dtype=torch.int64, device=c0.device)
        self.L, self.KVH, self.BS, self.F = len(caches), c0.shape[1], c0.shape[2], c0.shape[3]

    def move(self, path, q0=0):
        n = path.numel()
        c0 = self.c0
        _kv_move_kernel[(self.L, self.KVH)](c0, self.offs, self.slots[q0:], path, c0.stride(0), c0.stride(1),
                                            c0.stride(2), self.BS, N=n, NP=triton.next_power_of_2(n), F=self.F,
                                            num_warps=4)
