"""The DSpruce head inside vLLM's DFlash speculator (vllm/v1/worker/gpu/spec_decode/dflash/speculator.py, vLLM 0.34).

vLLM's DFlash drafts in one body pass: the query block [anchor (bonus) token, mask x K] per request, then
`sample_draft` on the K mask positions (greedy by default: draft_sample_method = "greedy").  `install(ckpt)` replaces
only that last part of `DFlashSpeculator._generate_draft`: the base logits of the K positions (the speculator's own
compute_draft_logits, i.e. the target's lm_head) get the DSpruce correction step by step, each step's draft being the
argmax of its corrected logits and the predecessor of the next step (as dspruce.serial.SerialDraft / zlab_chain).  The body
pass, the context K/V, the CUDA graphs, verification and acceptance stay vLLM's.  Batched over the requests of the
step; no host sync (it runs inside vLLM's FULL CUDA graph).

Only the greedy draft path is supported (draft_sample_method "greedy", the default): with "probabilistic" the
draft-logits cache would also need the corrected logits, which this patch does not write; install() refuses it.
vLLM runs the speculator in the engine-core process: run with VLLM_ENABLE_V1_MULTIPROCESSING=0 (eval_vllm.py
--inproc) so that the patch applied here is the one the engine uses.
A trained body (training/train.py --train-body) is given to vLLM as a draft directory: training/export_body.py.
DSPRUCE_ZERO_U=1 zeroes U (correction 0): drafts must then equal unpatched DFlash exactly (a plumbing check).
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from dspruce.head import corr_table_f32


class RFChain:
    """Batched DSpruce serial drafting from slot states u [N, K, d] and base logits [N, K, V] (fp32 tables, as
    dspruce.serial.SerialDraft): drafts [N, K] (greedy)."""

    def __init__(self, head, E_out):
        f = lambda t: t.detach().float()                                         # noqa: E731
        r = self.r = head.r
        self.m = head.m
        self.V = head.code.weight.shape[0]
        E = f(E_out[: self.V])
        codeN = F.normalize(f(head.code.weight), dim=-1) * (r ** 0.5)
        Wg, Wi = f(head.gate.weight), f(head.inp.weight)
        self.codeG, self.codeI = codeN @ Wg[:, :r].T, codeN @ Wi[:, :r].T         # [V, r]
        del codeN
        self.Wg_h, self.Wi_h = Wg[:, r:].contiguous(), Wi[:, r:].contiguous()
        self.bg, self.bi = f(head.gate.bias), f(head.inp.bias)
        self.Wh, self.bh = f(head.h2r.weight), f(head.h2r.bias)
        self.EU = corr_table_f32(head, E)                                       # [V, r] (E_out U [+ W_res])

    def draft(self, u, base, first, fused=None):
        """u [N, K, d], base [N, K, V] fp32, first [N] long -> drafts [N, K] long.  No host sync.
        fused (default: on CUDA when Triton imports): the K-step chain as one Triton kernel (chain_fused.py)."""
        if fused is None:
            fused = base.is_cuda and _fused_available()
        if fused:
            from dspruce.chain_fused import rf_chain_fused
            return rf_chain_fused(self, u, base, first)
        return self.draft_torch(u, base, first)

    def draft_torch(self, u, base, first):
        base = base.float()
        N, K, _ = base.shape
        sl = torch.topk(base, self.m, -1).indices                                # [N, K, m]
        hr = u.float() @ self.Wh.T + self.bh                                     # [N, K, r]
        Gh, Ih = hr @ self.Wg_h.T + self.bg, hr @ self.Wi_h.T + self.bi
        EUsl = self.EU[sl]                                                       # [N, K, m, r]
        s = hr.new_zeros(N, self.r)
        prev = first
        out = []
        for j in range(K):
            a = torch.sigmoid(self.codeG.index_select(0, prev) + Gh[:, j])
            s = a * s + (1 - a) * torch.tanh(self.codeI.index_select(0, prev) + Ih[:, j])
            corr = torch.einsum("nmr,nr->nm", EUsl[:, j], s)                     # [N, m]
            z = base[:, j].scatter_add(-1, sl[:, j], corr)                       # base + corr on the shortlist
            prev = z.argmax(-1)
            out.append(prev)
        return torch.stack(out, 1)


def _fused_available():
    if os.environ.get("DSPRUCE_CHAIN_FUSED", "1") == "0":
        return False
    try:
        import triton  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def rf_generate_draft(self, num_reqs, num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp,
                      cudagraph_runtime_mode=None):
    """DFlashSpeculator._generate_draft with the DSpruce correction (greedy).  Same body pass and buffers."""
    kw = {} if cudagraph_runtime_mode is None else {"cudagraph_runtime_mode": cudagraph_runtime_mode}
    last_hidden_states = self._run_model(num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp, **kw)
    K = self.num_speculative_steps
    num_sample = num_reqs * K
    h = last_hidden_states[self.sample_indices[:num_sample]]                    # [N*K, d], request-major
    base = self.compute_draft_logits(h, 0)                                      # its own dtype (fp32 in the chain)
    V = self._rf.V
    base = base[:, :V].reshape(num_reqs, K, V)
    Q = self.num_query_per_req
    first = self.input_buffers.input_ids[: num_reqs * Q: Q].long()              # each request's anchor token
    u = h.reshape(num_reqs, K, -1)
    drafts = self._rf.draft(u, base, first)
    if getattr(self, "_rf_check", None) is not None:   # DSPRUCE_CHAIN_CHECK=1: the torch chain on the same inputs (graph-safe)
        ref = self._rf.draft_torch(u, base, first)
        self._rf_check[0] += (drafts != ref).sum()
        self._rf_check[1] += drafts.numel()
        self._rf_check[2] += (ref != base.float().argmax(-1)).sum()
    self.draft_tokens[:num_reqs] = drafts.to(self.draft_tokens.dtype)


def load_rf(ckpt_path, E_out, K, device):
    from dspruce.head import head_from_state, load_ckpt
    st = load_ckpt(ckpt_path)            # .pt or HF release folder
    a = st["args"]
    V, d = st["head"]["code.weight"].shape[0], E_out.shape[1]
    head = head_from_state("RF", d, V, K, a, st["head"])
    head.load_state_dict(st["head"])
    if os.environ.get("DSPRUCE_ZERO_U") == "1":                  # correction table 0 (U and W_res)
        with torch.no_grad():
            head.U.weight.zero_()
            if head.W_res is not None:
                head.W_res.weight.zero_()
    return RFChain(head.to(device), E_out)


def install(ckpt_path):
    """Patch vLLM's DFlashSpeculator (this process) to draft with the DSpruce head of ckpt_path."""
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as S
    cls = S.DFlashSpeculator
    if getattr(cls, "_dspruce_chain", None):
        return
    orig_load = cls.load_model

    def load_model(self, target_model):
        orig_load(self, target_model)
        if self.use_draft_logits or self.draft_logits is not None:
            raise ValueError("vllm_chain supports draft_sample_method='greedy' only")
        if getattr(self, "draft_watermarker", None) is not None or getattr(self, "use_local_argmax_reduction", False):
            raise ValueError("vllm_chain: watermarking / local argmax reduction are not supported")
        W = self.model.lm_head.weight
        self._rf = load_rf(ckpt_path, W, self.num_speculative_steps, W.device)
        self._rf_check = None
        if os.environ.get("DSPRUCE_CHAIN_CHECK") == "1":
            import atexit
            self._rf_check = torch.zeros(3, dtype=torch.long, device=W.device)
            chk = self._rf_check
            atexit.register(lambda: print(f"[vllm_chain] check: fused != torch drafts {int(chk[0])} / {int(chk[1])}; "
                                          f"torch != base argmax {int(chk[2])}", flush=True))
        print(f"[vllm_chain] DSpruce head {ckpt_path} (zero U: {os.environ.get('DSPRUCE_ZERO_U') == '1'}), "
              f"K {self.num_speculative_steps}, V {self._rf.V}, r {self._rf.r}, m {self._rf.m}", flush=True)

    cls.load_model = load_model
    cls._generate_draft = rf_generate_draft
    cls._dspruce_chain = True
