"""The DSpruce drafter: a DFlash parallel backbone with the shortlist-restricted serial correction head (paper Sec. 4).

The DFlash body (dflash_model.py, z-lab's modeling_dflash.py unchanged) is initialised from the public checkpoint.
One drafting round, exactly as DFlash's own spec_generate:
  * context: fused features H_t = RMSNorm(W_c [h^(l_1); ...; h^(l_n)]) of every committed position (a growing draft
    KV cache; injected as extra keys/values into every draft layer, RoPE at the true positions);
  * block: [x_p (known), mask x K] embedded with the target's frozen input embedding at positions p..p+K,
    bidirectional inside the block;
  * slot states u_j = body output at block position j (j = 1..K), base logits b_j = E_out u_j (frozen target head).
The serial head (kind "RF" in checkpoints; kind "P" = no head, DFlash itself):
  logits_j = b_j + Delta_j,  Delta_j(v) = <E_out[v], U s_j> on the top-M shortlist S_j of b_j, 0 elsewhere,
  s_j = a_j * s_{j-1} + (1 - a_j) * tanh(W_in z_j),  a_j = sigmoid(W_g z_j),
  z_j = [sqrt(r) * normalize(code[x_{j-1}]); W_h u_j]       (x_0 = the known token x_p)
U starts at 0, so an untrained head equals DFlash exactly (paper Eq. 3-5).

Training (training/train.py): the target runs once per micro-batch; blocks start at random response positions b
(the known token x_b, slots predict x_{b+1..b+K}); all blocks of a sequence go through the body in one pass with a
block-sparse mask (each block sees the context features of positions < b and its own block), as in the DFlash paper.
Teacher for slot j = the target's next-token distribution at position b+j-1 (coarse KL over the top-512 + one tail
bin), weighted by w_j = exp(-(j-1)/gamma) (DFlash's position decay; gamma = 14 for K = 31, paper Eq. 8).
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- DFlash body
def body_class():
    """z-lab's DFlashDraftModel, taking target_layer_ids / block_size from config.dflash_config when present (Qwen3.5
    checkpoints set them there; for Qwen3 they equal the built-in rule)."""
    import dspruce.dflash_model as DM

    class DFlashBody(DM.DFlashDraftModel):
        def __init__(self, config):
            dc = getattr(config, "dflash_config", None) or {}
            if getattr(config, "block_size", None) is None and dc.get("block_size"):
                # z-lab's 2026-06-19 Qwen3.5 retrain keeps block_size only in dflash_config (MFD's DFlashDraftModel
                # reads it the same way)
                config.block_size = dc["block_size"]
            super().__init__(config)
            ids = dc.get("target_layer_ids")
            if ids and list(ids) != list(self.target_layer_ids):
                self.target_layer_ids = list(ids)
                self.fc = nn.Linear(len(ids) * config.hidden_size, config.hidden_size, bias=False)
            if not self.block_size:
                self.block_size = dc.get("block_size")

    return DFlashBody


def load_dflash(path, device, dtype=None, attn_impl="sdpa"):
    """Public DFlash checkpoint -> frozen body; fails if any weight is missing, unexpected or of another shape."""
    dtype = dtype or (torch.bfloat16 if device.type == "cuda" else torch.float32)
    body, info = body_class().from_pretrained(path, dtype=dtype, attn_implementation=attn_impl,
                                              output_loading_info=True)
    bad = {k: v for k, v in info.items() if v and k in ("missing_keys", "unexpected_keys", "mismatched_keys")}
    if bad:
        raise RuntimeError(f"{path}: weights do not match the DFlash body: {bad}")
    body.to(device).eval().requires_grad_(False)
    dc = getattr(body.config, "dflash_config", None) or {}
    mask_id = dc.get("mask_token_id")
    assert mask_id is not None and body.block_size, (path, dc, body.block_size)
    return body, int(mask_id)


def hs_layers(body):
    """Indices into `output_hidden_states` of the target layers the body reads (DFlash: hidden_states[id + 1])."""
    return [i + 1 for i in body.target_layer_ids]


# ----------------------------------------------------------------------------- serial head
class DSpruceHead(nn.Module):
    """The serial correction head on top of the DFlash slot states (kind "RF"; kind "P": no head)."""

    def __init__(self, kind: str, d: int, vocab: int, k: int, r: int = 256, m: int = 128, res: bool = False):
        super().__init__()
        assert kind in ("P", "RF")
        self.kind, self.k, self.r, self.m = kind, k, r, m
        self.W_res = None
        if kind == "RF":
            self.code = nn.Embedding(vocab, r)
            self.h2r = nn.Linear(d, r)
            self.U = nn.Linear(r, d, bias=False)
            self.gate = nn.Linear(2 * r, r)
            self.inp = nn.Linear(2 * r, r)
            nn.init.normal_(self.code.weight, std=1.0)
            nn.init.zeros_(self.U.weight)                  # no correction at the start: the head == DFlash
            if res:                                        # free per-token correction rows, added to E_out U
                self.W_res = nn.Embedding(vocab, r)
                nn.init.zeros_(self.W_res.weight)
        else:
            self.register_parameter("_none", None)

    def corr_table(self, E_out):
        """[V, r] correction table: corr_v = <table[v], s>.  E_out U (tied to the target's output embedding), plus the
        free rows W_res when res=True (zero at the start)."""
        EU = E_out @ self.U.weight.to(E_out.dtype)
        if self.W_res is not None:
            EU = EU + self.W_res.weight.to(EU.dtype)
        return EU

    def rf_states(self, u, prev):
        """s_1..s_K [N, K, r] for predecessors prev [N, K] (prev[:, j] = token before slot j)."""
        s = u.new_zeros(u.shape[0], self.r)
        hr = self.h2r(u)
        out = []
        for j in range(u.shape[1]):
            z = torch.cat([F.normalize(self.code(prev[:, j]), dim=-1) * math.sqrt(self.r), hr[:, j]], -1)
            a = torch.sigmoid(self.gate(z))
            s = a * s + (1 - a) * torch.tanh(self.inp(z))
            out.append(s)
        return torch.stack(out, 1)

    def forward(self, u, base, prev, E_out):
        """Teacher-forced logits [N, K, V] from slot states u [N, K, d] and base logits [N, K, V] (called through the
        module so that DDP synchronises the gradients)."""
        if self.kind == "P":
            return base
        s_idx = torch.topk(base.detach(), self.m, -1).indices                      # [N, K, M]
        states = self.rf_states(u.to(self.h2r.weight.dtype), prev)                  # [N, K, r]
        EU = self.corr_table(E_out)                                                 # [V, r]; <E_out[v], U s> = <EU[v], s>
        corr = torch.einsum("nkr,nkmr->nkm", states.to(EU.dtype), EU[s_idx])
        return base.scatter_add(-1, s_idx, corr.to(base.dtype))


def corr_table_f32(head, E_out):
    """fp32 [V, r] correction table of a serial head (DSpruceHead, with or without W_res)."""
    EU = E_out.detach().float() @ head.U.weight.detach().float()
    W = getattr(head, "W_res", None)
    if W is not None:
        EU = EU + W.weight.detach().float()
    return EU


def head_from_state(kind, d, vocab, k, args, state=None):
    """DSpruceHead matching a checkpoint (its args; W_res present in the state dict -> res=True)."""
    a = args or {}
    res = state is not None and "W_res.weight" in state
    return DSpruceHead(kind, d, vocab, k, a.get("r", 256), a.get("m", 128), res=res)


# ----------------------------------------------------------------------------- training forward
def blocks_from_anchors(rows, anchors, B, device):
    """(rows, a) from dspruce.train_utils.sample_anchors (a = b - 1) -> block starts [B, N] (padding 0) and a valid mask."""
    b = anchors + 1
    counts = torch.bincount(rows, minlength=B)
    N = int(counts.max()) if len(rows) else 0
    starts = torch.zeros(B, max(N, 1), dtype=torch.long, device=device)
    valid = torch.zeros(B, max(N, 1), dtype=torch.bool, device=device)
    order = torch.argsort(rows, stable=True)
    r_s, b_s = rows[order], b[order]
    first = torch.cumsum(counts, 0) - counts
    slot = torch.arange(len(r_s), device=device) - first[r_s]
    starts[r_s, slot] = b_s
    valid[r_s, slot] = True
    return starts, valid


def body_blocks(body, feats, x, starts, valid, mask_id, embed, grad=False):
    """All blocks of each sequence through the body in one pass (block-sparse mask); grad=True when the body trains
    (body may then be DDP-wrapped).
    feats [B, L, n*d] raw target features, x [B, L] tokens, starts/valid [B, N] -> slot states u [B, N, K, d]."""
    with torch.set_grad_enabled(grad):
        return _body_blocks(body, feats, x, starts, valid, mask_id, embed)


def _body_blocks(body, feats, x, starts, valid, mask_id, embed):
    B, L = x.shape
    N = starts.shape[1]
    K1 = (body.module if hasattr(body, "module") else body).block_size
    dev = x.device
    ar = torch.arange(K1, device=dev)
    pos_blk = starts[:, :, None] + ar                                               # [B, N, K1]
    ids = torch.full((B, N, K1), mask_id, dtype=torch.long, device=dev)
    ids[:, :, 0] = x.gather(1, starts)
    with torch.no_grad():
        noise = embed(ids.view(B, N * K1))                                          # the target's frozen embedding
    position_ids = torch.cat([torch.arange(L, device=dev).expand(B, L), pos_blk.view(B, N * K1)], 1)
    ctx_ok = torch.arange(L, device=dev)[None, None, :] < (starts * valid)[:, :, None]   # padding blocks: no context
    ctx_ok = ctx_ok[:, :, None, :].expand(B, N, K1, L).reshape(B, N * K1, L)
    blk = torch.arange(N, device=dev).repeat_interleave(K1)
    same = (blk[:, None] == blk[None, :]).expand(B, N * K1, N * K1)
    mask = torch.cat([ctx_ok, same], -1)[:, None]                                  # [B, 1, N*K1, L + N*K1]
    h = body(position_ids=position_ids, attention_mask=mask, noise_embedding=noise, target_hidden=feats,
             use_cache=False, is_causal=False)
    return h.view(B, N, K1, -1)[:, :, 1:]


def coarse_kl_rows(tgt_top, logits):
    """Per-row KL(q || p) over top-k(q) plus one tail bucket; tgt_top = (log q values, indices) of the top-k."""
    lp = torch.log_softmax(logits.float(), -1)
    lq_k, idx = tgt_top
    lp_k = lp.gather(-1, idx)
    q_tail = (1 - lq_k.exp().sum(-1)).clamp_min(1e-12)
    p_tail = (1 - lp_k.exp().sum(-1)).clamp_min(1e-12)
    return (lq_k.exp() * (lq_k - lp_k)).sum(-1) + q_tail * (q_tail.log() - p_tail.log())


def lead_len(match):
    """match [N, K] bool -> length of the leading run of True per row [N] (accepted drafts under that match)."""
    return match.long().cumprod(-1).sum(-1)


def dspruce_loss(head, body, feats, last, x, rows, anchors, mask_id, embed, E_out, kl_topk=512, gamma=7.0,
                   body_grad=False):
    """Loss and metrics for one micro-batch.  rows/anchors from sample_anchors (a = b - 1).
    body_grad=True: the body trains too (gradients reach it through the base logits and through the head's input);
    the base metrics are then those of the current body."""
    B, L = x.shape
    starts, valid = blocks_from_anchors(rows, anchors, B, x.device)
    u = body_blocks(body, feats, x, starts, valid, mask_id, embed, grad=body_grad)[valid]   # [Nb, K, d]
    r_v = torch.arange(B, device=x.device)[:, None].expand_as(starts)[valid]
    b_v = starts[valid]
    K = u.shape[1]
    pos = b_v[:, None] + torch.arange(K, device=x.device)                          # slot j <- teacher at b + j - 1
    with torch.no_grad():
        teacher = (last[r_v[:, None], pos] @ E_out.T).float()
        tq = torch.log_softmax(teacher, -1)
        top = torch.topk(tq, kl_topk, -1) if kl_topk > 0 else None
        t_arg = teacher.argmax(-1)
    with torch.set_grad_enabled(body_grad and torch.is_grad_enabled()):
        base = (u @ E_out.T).float()
    prev = torch.cat([x[r_v, b_v][:, None], x[r_v[:, None], pos[:, :-1] + 1]], 1)   # x_b, x_{b+1}, ..., x_{b+K-1}
    logits = head(u, base, prev, E_out)                                             # head may be DDP-wrapped
    mod = head.module if hasattr(head, "module") else head
    if top is not None:
        kl = coarse_kl_rows(top, logits)                                            # [Nb, K]
    else:
        kl = (tq.exp() * (tq - torch.log_softmax(logits, -1))).sum(-1)
    w = torch.exp(-torch.arange(K, device=x.device, dtype=torch.float32) / gamma)
    loss = (kl * w).sum() / (kl.shape[0] * w.sum())
    with torch.no_grad():
        kl_base = coarse_kl_rows(top, base) if top is not None else kl
        m_base = base.argmax(-1) == t_arg
        m_head = logits.argmax(-1) == t_arg
        tag = mod.kind
        # shortlist recall: the target's argmax is among the top-m base logits (the head can only correct inside them)
        recall = (torch.topk(base, mod.m, -1).indices == t_arg[..., None]).any(-1).float().mean()
        parts = {f"{tag}/kl_head": float((kl * w).sum() / (kl.shape[0] * w.sum())),
                 f"{tag}/kl_base": float((kl_base * w).sum() / (kl.shape[0] * w.sum())),
                 f"{tag}/top1_pos1_base": float(m_base[:, 0].float().mean()),
                 f"{tag}/top1_pos1_head": float(m_head[:, 0].float().mean()),
                 f"{tag}/top1_mean_base": float(m_base.float().mean()),
                 f"{tag}/top1_mean_head": float(m_head.float().mean()),
                 f"{tag}/lead_base": float(lead_len(m_base).float().mean()),
                 f"{tag}/lead_head": float(lead_len(m_head).float().mean()),
                 f"{tag}/recall_m": float(recall),
                 "blocks": float(kl.shape[0])}
    return loss, parts


def save_head(path, head, opt, step, args, body_dir, layers, extra=None, body=None):
    """body: the trained body (saved as "body"; loaders then replace the public weights of body_dir with it)."""
    tmp = path + ".tmp"
    torch.save({"head": head.state_dict(), "opt": None if opt is None else opt.state_dict(), "step": step,
                "args": args, "kind": head.kind, "dflash_dir": os.path.abspath(body_dir), "layers": layers,
                **({"body": body.state_dict()} if body is not None else {}), **(extra or {})}, tmp)
    os.replace(tmp, path)


def load_trained_body(body, st):
    """Load a checkpoint's trained body (if any) into a body built from dflash_dir; strict.  Returns True if loaded."""
    sd = st.get("body") if st else None
    if sd is None:
        return False
    p = next(body.parameters())
    body.load_state_dict({k: v.to(dtype=p.dtype) for k, v in sd.items()}, strict=True)
    return True


def load_ckpt(path):
    """A DSpruce checkpoint as the dict the loaders use ({"head", "body", "args", "step", "layers"}), from either a
    training checkpoint (.pt) or a Hugging Face release folder (dspruce/dspruce_head.safetensors +
    dspruce/dspruce_config.json, and model.safetensors = the trained DFlash backbone when it was trained with the head;
    no backbone = the base drafter's own weights).  The head sits in a subfolder because vLLM and SGLang load every
    top-level *.safetensors of a draft model directory.  Folders with the head files at the top level, also under the
    method's earlier name (dfork_head.safetensors + dfork_config.json), load the same way."""
    if os.path.isdir(path):
        import json
        from safetensors.torch import load_file
        hd, prefix = next(((d, p) for d in (os.path.join(path, "dspruce"), path) for p in ("dspruce", "dfork")
                           if os.path.exists(os.path.join(d, f"{p}_config.json"))), (None, None))
        assert hd is not None, f"{path}: no dspruce/dspruce_config.json (not a DSpruce release folder)"
        with open(os.path.join(hd, f"{prefix}_config.json")) as f:
            cfg = json.load(f)
        body_file = os.path.join(path, "model.safetensors")
        return {"head": load_file(os.path.join(hd, f"{prefix}_head.safetensors")),
                "body": load_file(body_file) if cfg.get("backbone_trained") and os.path.exists(body_file) else None,
                "args": {"r": cfg["rank_r"], "m": cfg["shortlist_M"]},
                "step": cfg.get("step"), "layers": cfg.get("target_hidden_states_indices")}
    return torch.load(path, map_location="cpu", weights_only=False)
