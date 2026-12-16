"""The tree part of DSpruce's verify attention in vLLM (dspruce.vllm_tree._tree_attention) as one Triton kernel per
layer: attention among the n = 1 + N tree tokens under the ancestor mask, merged by LSE with the attention over the
past (FlashAttention's output and LSE; +inf LSE = no past, as vLLM's merge_attn_states).  The tree tokens' keys /
values are the layer's own key / value inputs (after RoPE / norm, the same values the KV cache receives), read
directly.  Grid: query heads x blocks of 16 queries (GQA: kv head = head // group).  q.k and p.v on bf16 tensor
cores with fp32 accumulation (as FlashAttention), softmax / LSE merge in fp32; under TRITON_INTERPRET=1 the dots run
in fp32 (tests).  No host sync: CUDA-graph capturable.  Any n (K = 31: 1 + 64 = 65): keys padded to the next power
of two (>= 16) and masked, query blocks past n masked.

  tree_attention_fused(query, key, value, anc_u8, p_out, p_lse, out, scale)
    query [>= n, H, D], key / value [>= n, KVH, D] (bf16), anc_u8 [n, n] uint8 (1 = key visible to query),
    p_out [n, H, D], p_lse [H, n] fp32, out [n, H, D] (written).
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_INTERP = os.environ.get("TRITON_INTERPRET") == "1"


@triton.jit(do_not_specialize=["scale", "q_s0", "q_s1", "k_s0", "k_s1", "v_s0", "v_s1", "po_s0", "po_s1", "pl_s0",
                               "pl_s1", "o_s0", "o_s1"])
def _tree_attn_kernel(Q, Kn, Vn, ANC, PO, PL, OUT, scale,
                      q_s0, q_s1, k_s0, k_s1, v_s0, v_s1, po_s0, po_s1, pl_s0, pl_s1, o_s0, o_s1,
                      G: tl.constexpr, N: tl.constexpr, NP: tl.constexpr, D: tl.constexpr, BQ: tl.constexpr,
                      TC: tl.constexpr):
    # N = 1 + nodes (any size), NP = next power of two >= max(N, 16): rows / keys past N are masked
    h = tl.program_id(0)
    qb = tl.program_id(1)
    kh = h // G
    rq = qb * BQ + tl.arange(0, BQ)
    rn = tl.arange(0, NP)
    rd = tl.arange(0, D)
    qm = rq < N
    km = rn < N
    q = tl.load(Q + rq[:, None] * q_s0 + h * q_s1 + rd[None, :], mask=qm[:, None], other=0.0)          # [BQ, D] bf16
    k = tl.load(Kn + rn[:, None] * k_s0 + kh * k_s1 + rd[None, :], mask=km[:, None], other=0.0)        # [NP, D]
    v = tl.load(Vn + rn[:, None] * v_s0 + kh * v_s1 + rd[None, :], mask=km[:, None], other=0.0)
    if TC:
        s = tl.dot(q, tl.trans(k))                                                     # bf16 TC, fp32 acc
    else:
        s = tl.dot(q.to(tl.float32), tl.trans(k.to(tl.float32)), input_precision="ieee")
    s = s * scale
    anc = tl.load(ANC + rq[:, None] * N + rn[None, :], mask=qm[:, None] & km[None, :], other=0)
    # padded query rows see their own (zero) key only, so their softmax stays finite; they are not stored
    vis = (anc != 0) | ((~qm)[:, None] & (rn[None, :] == 0))
    s = tl.where(vis, s, float("-inf"))
    m = tl.max(s, axis=1)
    p = tl.exp(s - m[:, None])
    l = tl.sum(p, axis=1)
    if TC:
        t_out = tl.dot(p.to(v.dtype), v) / l[:, None]                                  # [BQ, D] fp32
    else:
        t_out = tl.dot(p, v.to(tl.float32), input_precision="ieee") / l[:, None]
    t_lse = m + tl.log(l)
    pl = tl.load(PL + h * pl_s0 + rq * pl_s1, mask=qm, other=float("inf")).to(tl.float32)
    pl = tl.where(pl == float("inf"), float("-inf"), pl)                                # FA: +inf = empty past
    po = tl.load(PO + rq[:, None] * po_s0 + h * po_s1 + rd[None, :], mask=qm[:, None], other=0.0).to(tl.float32)
    mx = tl.maximum(pl, t_lse)
    wp = tl.exp(pl - mx)
    wt = tl.exp(t_lse - mx)
    # no past (wp == 0): the tree part alone (also when FlashAttention leaves an empty row's output unset / NaN)
    o = tl.where(wp[:, None] == 0.0, t_out, (wp[:, None] * po + wt[:, None] * t_out) / (wp + wt)[:, None])
    tl.store(OUT + rq[:, None] * o_s0 + h * o_s1 + rd[None, :], o.to(OUT.dtype.element_ty), mask=qm[:, None])


def tree_attention_fused(query, key, value, anc_u8, p_out, p_lse, out, scale):
    n = anc_u8.shape[0]
    H, D = query.shape[1], query.shape[2]
    KVH = key.shape[1]
    assert query.stride(2) == 1 and key.stride(2) == 1 and value.stride(2) == 1 and p_out.stride(2) == 1 \
        and out.stride(2) == 1
    assert D & (D - 1) == 0 and D >= 16, (n, D)
    BQ = 16
    NP = max(16, triton.next_power_of_2(n))
    _tree_attn_kernel[(H, triton.cdiv(n, BQ))](query, key, value, anc_u8, p_out, p_lse, out, float(scale),
                                               query.stride(0), query.stride(1), key.stride(0), key.stride(1),
                                               value.stride(0), value.stride(1), p_out.stride(0), p_out.stride(1),
                                               p_lse.stride(0), p_lse.stride(1), out.stride(0), out.stride(1),
                                               G=H // KVH, N=n, NP=NP, D=D, BQ=BQ, TC=not _INTERP,
                                               num_warps=4 if NP <= 64 else 8)
    return out


def tree_attention_torch(query, kv_cache, slot_mapping, anc, p_out, p_lse, out, scale, p_bf16=False):
    """Reference (the first torch version: keys / values read back from the paged cache through the slot mapping),
    kv_cache [blocks, KVH, BS, 2D]; anc bool or uint8.  p_bf16: the unnormalised weights exp(s - max) rounded to
    bf16 before the product with V (as the tensor-core kernel and FlashAttention do), the normaliser in fp32."""
    n = anc.shape[0]
    H, D = query.shape[1], query.shape[2]
    key_cache, value_cache = kv_cache.transpose(1, 2).split(D, dim=-1)
    bs = key_cache.shape[1]
    sl = slot_mapping[:n].long().clamp_min(0)
    k = key_cache[sl // bs, sl % bs].float()
    v = value_cache[sl // bs, sl % bs].float()
    kvh = k.shape[1]
    if H != kvh:
        k = k.repeat_interleave(H // kvh, dim=1)
        v = v.repeat_interleave(H // kvh, dim=1)
    s = torch.einsum("qhd,khd->hqk", query[:n].float(), k) * scale
    s = s.masked_fill(~(anc != 0)[None], float("-inf"))
    t_lse = torch.logsumexp(s, -1)                                            # [H, n]
    if p_bf16:
        mx_ = s.amax(-1, keepdim=True)
        pe = torch.exp(s - mx_)
        t_out = torch.einsum("hqk,khd->qhd", pe.to(torch.bfloat16).float(), v) / pe.sum(-1).T[:, :, None]
    else:
        t_out = torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), v)         # [n, H, D]
    pl = p_lse.float().masked_fill(p_lse == float("inf"), float("-inf"))      # [H, n]
    mx = torch.maximum(pl, t_lse)
    wp, wt = torch.exp(pl - mx).T[:, :, None], torch.exp(t_lse - mx).T[:, :, None]
    out[:n] = ((wp * p_out[:n].float() + wt * t_out) / (wp + wt)).to(out.dtype)
    return out
