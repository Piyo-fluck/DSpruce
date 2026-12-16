"""DForkTree's n-gram path score, restored.  In the released code (github Perseus037/DForkTree, latest commit
c0895fc1, no issues filed) tree_ops.ngram_path_fn computes the PMI table T and then returns `fn`, which it never
defines: the inner function was dropped, and the official builder fails with NameError on its first tree.  This plugin (SGLANG_PLUGINS ... ,dforktree_fix; only the DForkTree baseline loads it) puts back that inner
function, written from the paper (arXiv 2611.12356v2, Section 4.2, Eq. 4) and from the interface beam_tree calls it with,
and changes nothing else of DForkTree:

  log q~_k(c | u_<k) = log q_k(c) + lam(u_<k) T(u_{k-2}, u_{k-1}, c)
                       - log( rho_k + sum_{z in C_k} q_k(z) exp(lam(u_<k) T(u_{k-2}, u_{k-1}, z)) )

  C_k: the drafter's top-M candidates at position k (ids / lp, M = 16); rho_k: the tail mass outside them (rest), one
  more class with T = 0; lam = lam_a (0.3) if every token of the path is the top-1 candidate at its position (beam_tree's
  `al`), lam_p (0.6) after the path has left the spine; u_0 = the root, u_-1 = the token before it (pre1), as the code's
  E = [pre1, root, ids] layout.  beam_tree(s, cand, pc, ppc, al): cand = the parent's candidate index (slot s - 1),
  pc / ppc = the grandparent's / great-grandparent's; the first slot keeps q_1 (c0 in fc1_builder), as the paper.
  lam_a = lam_p = 0 gives back the drafter's marginals (DDTree's scores), as the paper states."""
_registered = False


def register():
    global _registered
    if _registered:
        return
    from dforktree import fc1_plugin
    fc1_plugin.register()                               # puts DForkTree's directory on sys.path (idempotent)
    import torch
    import tree_ops

    def ngram_path_fn(ng, order, ids, lp, rest, pre1, root, lam_a, lam_p):
        S, M = ids.shape                                # (as released, up to `T = T.float()`)
        E = torch.cat([pre1.reshape(1, 1).expand(1, M), root.reshape(1, 1).expand(1, M), ids], 0)
        ch = E[3:S + 2]
        if order == 2:
            T = ng.pmi(2, None, None, E[2:S + 1][:, :, None], ch[:, None, :])
        elif order == 3:
            T = ng.pmi(3, None, E[1:S][:, :, None, None], E[2:S + 1][:, None, :, None], ch[:, None, None, :])
        else:
            T = ng.pmi(4, E[0:S - 1][:, :, None, None, None], E[1:S][:, None, :, None, None],
                       E[2:S + 1][:, None, None, :, None], ch[:, None, None, None, :])
        T = T.float()
        lpf, restf = lp.float(), rest.float()

        def fn(s, cand, pc, ppc, al):                   # -> [W, M] log q~_s over slot s's candidates
            Ts = T[s - 1]
            if order == 2:
                t = Ts[cand]
            elif order == 3:
                t = Ts[pc, cand]
            else:
                t = Ts[ppc, pc, cand]
            lam = lam_p + (lam_a - lam_p) * al.float()  # al: the path so far is all top-1 (the spine)
            x = lpf[s][None, :] + lam[:, None] * t
            den = torch.logaddexp(torch.logsumexp(x, -1, keepdim=True), restf[s].reshape(1, 1))
            return x - den
        return fn

    tree_ops.ngram_path_fn = ngram_path_fn
    print("[dforktree_fix] tree_ops.ngram_path_fn restored (paper Eq. 4)", flush=True)
    _registered = True
