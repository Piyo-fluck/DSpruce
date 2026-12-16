"""DDTree's tree in DForkTree's SGLang engine (Qwen3.5 SGLang tables).  With DFORK_DDTREE=1 this plugin makes
DForkTree's own builder run its own n-gram-free branch, fc1_builder.Builder(logits, ngram=False): path scores = the
product of the drafter's marginals over its top-16 candidates with the tail mass kept (DForkTree's lambda = 0), and the
exact top-B tree from DForkTree's layer-wise GPU search.  DForkTree's paper uses this equivalence (Section 4.2: "With
lambda_a = lambda_p = 0, DForkTree reduces to DDTree"; Appendix E: its search reaches the official heap's acceptance
within 1%) and runs DDTree with blocks of 16 and 32 nodes on its verifier (Table 1, Appendix F).  Nothing of DForkTree is
changed: the keyword is the builder's own argument, which the released verify_branch does not expose."""
import os

_registered = False


def register():
    global _registered
    if _registered or os.environ.get("DFORK_DDTREE", "0") != "1":
        return
    from dforktree import fc1_plugin
    fc1_plugin.register()                               # puts DForkTree's directory on sys.path (idempotent)
    import fc1_builder
    base = fc1_builder.Builder

    class DDTreeBuilder(base):
        def __init__(self, logits, ngram=True, compile_build=False):
            super().__init__(logits, ngram=False, compile_build=compile_build)

    fc1_builder.Builder = DDTreeBuilder
    print("[dforktree_ddtree] fc1_builder.Builder(ngram=False): DDTree's scores in DForkTree's engine", flush=True)
    _registered = True
