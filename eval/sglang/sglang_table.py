"""The SGLang tables (paper Tables 4, 5 and 8-10): MFD's engine protocol (MFD paper Sec. 5.3, Appendices H / I, Table 2,
Figure 5).  One server per configuration with MFD's launcher (inference/sglang/launch_server.sh: CUDA graphs, radix
cache off, mem fraction 0.6, max running requests 32) plus --attention-backend flashinfer (MFD's tree mask lives in the
flashinfer backend; FA3, SGLang's default on H100, verifies trees with a causal mask), and MFD's client
(bench_client.py = MFD's bench_client.py + prompts files + the prefill probe).  A server is started once per entry and
serves every (part, temperature, benchmark / concurrency) of it.  Every result is one JSON file, skipped when present
(a rerun resumes).

  part b1    batch 1, MFD Table 2: decode speed with the prefill excluded (--prefill-probe), the 8 benchmarks of the HF
             tables (eval/dump_mfd_prompts.py output, first turns, official counts), T = 0 / 1, 2048 tokens; every
             method in bf16 and trees at B in {31, 63}
  part sweep MFD Appendix I / Figure 5: closed loop, 320 requests (one per benchmark in turn), concurrency
             1 / 2 / 4 / 8 / 16 / 32, steady-state output throughput with the prefills of new requests, T = 0 / 1;
             drafters in FP8 (MFD / MFD-D as released; every option at the better of bf16 and FP8), trees over budgets
             in {7, 15, 31, 63}, the DFlash chain over 16 tokens and, from batch 4, 8-token blocks

Configurations (Qwen3 targets 4b / 8b; SGLang v0.5.22 with MFD's patch and integrations/sglang/apply_dspruce.py):
  ar                     autoregressive
  chain<L>               SGLang's own DFLASH chain, z-lab drafter, L tokens per block
  ddtree<B>              z-lab drafter in MFD's tree engine (DDTree), budget B
  mfd<B> / mfdd          MFD (8 modes, its 64K draft vocabulary), budget B / MFD-D with MFD's switch preset
                         (configs/mfdd-switch-qwen3-<t>.env)
  dspruce<B>             DSpruce in MFD's tree engine (beam 8, budget B, the drafter on a block of 32)
  dspruce<B>b16          the same with the drafter on a block of 16 (B <= 15)
  dspruce_chain<L>       DSpruce (chain) on SGLang's own DFLASH chain path (causal verify of L = 8 / 16 / 32 tokens,
                         the drafter on a block of L; dspruce.sglang_tree.DSpruceChainSampler)
  dspruce_chain_tree     DSpruce (chain) in MFD's tree engine (beam 1, 31 nodes)
Qwen3.5-4B (targets q35 = thinking, 4096 tokens; q35p = DForkTree's Table 1 setting: no thinking, 2048 tokens, no
AIME25), batch 1 only, on DForkTree's engine where noted (integrations/sglang_dforktree):
  ar, chain<L>, dspruce_chain<L>  as above
  dforktree              DForkTree's official engine and n-gram table (FC1_DFLASH_TREE, 32 nodes, block 24)
  ddtree                 DDTree's scores in DForkTree's engine (block 16, 32 nodes, as DForkTree's DDTree baseline)
  dspruce<B>             DSpruce's tree in DForkTree's engine (dspruce_fc1 replaces only its tree builder; block 32)

Entries (--plan, comma-separated): <target>/<cfg>[@<impl>][+fp8]=<parts>, parts '.'-separated (b1, sweep), e.g.
4b/ddtree63=b1.sweep, 4b/ddtree63+fp8=sweep, 8b/dspruce15+fp8=sweep.  @<impl>: DSPRUCE_BEAM_IMPL of a DSpruce
configuration (default --beam-impl = 11, the paper's).  +fp8: the drafter's linear layers in FP8
(--speculative-draft-model-quantization w8a8_fp8: SGLang's online per-channel weights / per-token activations, MFD
Appendix I).  The entries are spread over the GPUs longest first by an estimate of their time (est_min).
--timing N: MFD's per-stage round timer (SGLANG_DFLASH_DDTREE_TIMING, events only) in every speculative server.

Models: Hugging Face ids by default; with --models DIR, local copies DIR/<org>/<name>.  DSpruce drafters: --dspruce-4b /
--dspruce-8b / --dspruce-q35 = a DSpruce release folder (head + trained backbone; used as both the head checkpoint and
the SGLang draft model) or a training output directory (final.pt plus draft_b32/ and draft_b16/ from
training/export_body.py).
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BENCH = ["gsm8k", "math500", "aime25", "humaneval", "mbpp", "livecodebench", "mt-bench", "alpaca"]
CONC = [1, 2, 4, 8, 16, 32]
PLUGINS = "smg-servicer,smg-zmq"     # SGLang's default plugins; DForkTree-engine configurations add theirs
ARGS = None                          # the parsed arguments (paths)


def hub(repo):
    """A model: the Hugging Face id, or the local copy <--models>/<org>/<name>."""
    return os.path.join(ARGS.models, repo) if ARGS.models else repo


def dspruce_paths(target, block=32):
    """(head checkpoint, SGLang draft model directory) of the target's DSpruce drafter."""
    d = {"4b": ARGS.dspruce_4b, "8b": ARGS.dspruce_8b, "q35": ARGS.dspruce_q35, "q35p": ARGS.dspruce_q35}[target]
    assert d, f"--dspruce-{'q35' if target.startswith('q35') else target} is required for the DSpruce rows"
    if os.path.exists(os.path.join(d, "final.pt")):
        return os.path.join(d, "final.pt"), os.path.join(d, f"draft_b{block}")
    assert block == 32, "a release folder holds the block-32 drafter; export draft_b16 with training/export_body.py"
    return d, d


def q35_cfg_args(cfg, code_dir, beam_impl):
    """Qwen3.5-4B (batch-1 table).  '_EXTRA' = sglang.launch_server arguments."""
    zl = hub("z-lab/Qwen3.5-4B-DFlash")
    if cfg == "ar":
        return {}, ["--mode", "ar"]
    if cfg.startswith("dspruce_chain"):
        ck, dr = dspruce_paths("q35")
        return ({"SGLANG_DSPRUCE_CHAIN": "1", "SGLANG_DSPRUCE_CODE": code_dir, "SGLANG_DSPRUCE_CKPT": ck},
                ["--mode", "chain", "--draft", dr, "--chain-tokens", cfg[len("dspruce_chain"):]])
    if cfg.startswith("chain"):
        return {}, ["--mode", "chain", "--draft", zl, "--chain-tokens", cfg[5:]]
    tree = {"FC1_TREE64": "1", "FC1_BRANCH_PILOT": "1", "FC1_FUSED": "1"}
    if cfg == "dforktree":
        return (dict(tree, FC1_TREE_N="32", FC1_DRAFT_BLOCK="24",
                     FC1_NGRAM_PATH=os.path.join(ARGS.dforktree, "data/ngram_counts.npz"),
                     SGLANG_PLUGINS=PLUGINS + ",dforktree,dforktree_fix",
                     _EXTRA=f"--speculative-algorithm FC1_DFLASH_TREE --speculative-draft-model-path {zl}"),
                ["--mode", "ar"])
    if cfg == "ddtree":                 # DDTree's scores in DForkTree's engine (its Builder(ngram=False), = lambda 0),
        return (dict(tree, FC1_TREE_N="32", FC1_DRAFT_BLOCK="16", DFORK_DDTREE="1",   # DForkTree's DDTree baseline:
                     SGLANG_PLUGINS=PLUGINS + ",dforktree,dforktree_ddtree",        # blocks of 16, 32 nodes
                     _EXTRA=f"--speculative-algorithm FC1_DFLASH_TREE --speculative-draft-model-path {zl}"),
                ["--mode", "ar"])
    if cfg.startswith("dspruce"):
        b = int(cfg[len("dspruce"):])
        ck, dr = dspruce_paths("q35")
        return (dict(tree, FC1_TREE_N=str(b + 1), FC1_DRAFT_BLOCK="32", DSPRUCE_FC1="1", SGLANG_DSPRUCE_CODE=code_dir,
                     SGLANG_DSPRUCE_CKPT=ck, SGLANG_DSPRUCE_BEAM="8", DSPRUCE_BEAM_IMPL=str(beam_impl),
                     SGLANG_PLUGINS=PLUGINS + ",dforktree,dspruce_fc1",
                     _EXTRA=f"--speculative-algorithm FC1_DFLASH_TREE --speculative-draft-model-path {dr}"),
                ["--mode", "ar"])
    raise ValueError(cfg)


def cfg_args(cfg, target, code_dir, beam_impl):
    """-> (environment, launch_server.sh arguments) of a configuration."""
    if target in ("q35", "q35p"):
        # batch-1 table (DForkTree's engine is batch 1): one running request for every row.  SGLang reserves the GDN
        # state of every draft token for each running request, which at 32 requests does not fit for 32 / 64 tokens
        env, la = q35_cfg_args(cfg, code_dir, beam_impl)
        return env, la + ["--max-running-requests", "1"]
    S = target.upper()
    zl = hub(f"z-lab/Qwen3-{S}-DFlash-b16")
    MS = ARGS.mfd_sglang
    vocab = f"{MS}/vocab/draft_vocab_qwen3-{target}_64k.json"
    if cfg == "ar":
        return {}, ["--mode", "ar"]
    if cfg.startswith("dspruce_chain") and cfg[len("dspruce_chain"):].isdigit():
        ck, dr = dspruce_paths(target)
        return ({"SGLANG_DSPRUCE_CHAIN": "1", "SGLANG_DSPRUCE_CODE": code_dir, "SGLANG_DSPRUCE_CKPT": ck},
                ["--mode", "chain", "--draft", dr, "--chain-tokens", cfg[len("dspruce_chain"):]])
    if cfg.startswith("chain"):
        return {}, ["--mode", "chain", "--draft", zl, "--chain-tokens", cfg[5:]]
    if cfg.startswith("ddtree"):
        return {}, ["--mode", "ddtree", "--budget", cfg[6:], "--num-modes", "1", "--draft", zl]
    if cfg == "mfdd":
        return {}, ["--engine-config", f"{MS}/configs/mfdd-switch-qwen3-{target}.env", "--draft",
                    hub(f"hhhhhhy5/MFD-D-Qwen3-{S}"), "--draft-vocab", vocab]
    if cfg.startswith("mfd"):
        return {}, ["--mode", "ddtree", "--budget", cfg[3:], "--num-modes", "8", "--draft", hub(f"hhhhhhy5/MFD-Qwen3-{S}"),
                    "--draft-vocab", vocab]
    ck, dr = dspruce_paths(target)
    dsp = {"SGLANG_DFLASH_DDTREE_TREE": "dspruce", "SGLANG_DSPRUCE_CODE": code_dir, "SGLANG_DFLASH_DDTREE_BLOCK_SIZE": "32",
           "SGLANG_DSPRUCE_CKPT": ck, "DSPRUCE_BEAM_IMPL": beam_impl}
    if cfg == "dspruce_chain_tree":
        return dict(dsp, SGLANG_DSPRUCE_BEAM="1"), ["--mode", "ddtree", "--budget", "31", "--num-modes", "1", "--draft",
                                                    dr]
    if cfg.startswith("dspruce") and cfg.endswith("b16"):   # dspruce<B>b16, B <= 15: the drafter on a block of 16
        _, dr16 = dspruce_paths(target, 16)
        return (dict(dsp, SGLANG_DSPRUCE_BEAM="8", SGLANG_DFLASH_DDTREE_BLOCK_SIZE="16"),
                ["--mode", "ddtree", "--budget", cfg[len("dspruce"):-3], "--num-modes", "1", "--draft", dr16])
    if cfg.startswith("dspruce"):
        return dict(dsp, SGLANG_DSPRUCE_BEAM="8"), ["--mode", "ddtree", "--budget", cfg[len("dspruce"):], "--num-modes",
                                                    "1", "--draft", dr]
    raise ValueError(cfg)


def parse_entry(s, args):
    """'<target>/<cfg>[@impl][+fp8]=<parts>' -> dict."""
    head, _, parts = s.partition("=")
    target, _, cfg = head.partition("/")
    fp8 = cfg.endswith("+fp8")
    cfg = cfg[:-4] if fp8 else cfg
    cfg, _, impl = cfg.partition("@")
    assert target in ("4b", "8b", "q35", "q35p") and parts, s
    return {"target": target, "cfg": cfg, "impl": impl, "fp8": fp8 and cfg != "ar", "parts": parts.split(".")}


def entry_tag(e):
    return e["cfg"] + (f"_i{e['impl']}" if e["impl"] else "") + ("_fp8" if e["fp8"] else "")


def concs(e, args):
    # MFD: 8-token chain blocks from batch 4 (the DFlash chain; DSpruce (chain) dspruce_chain8 by the same rule)
    return [c for c in args.conc if not (e["cfg"] in ("chain8", "dspruce_chain8") and c < 4)]


def est_min(e, args):
    """Rough minutes of an entry (H100; 4B; 8B x 1.2, AR x 1.5).  Qwen3.5, batch 1 over the full prompt sets at T = 0: q35 (thinking, 4096) 2.37 M output tokens per row (the HF table's AR lengths), AR 204
    tok/s; q35p (no thinking, 2048) about 0.44 M tokens; speedups below the GSM8K ones on the other
    benchmarks (about 0.8 of them); + 5 min per server start."""
    ar = e["cfg"] == "ar"
    if e["target"] in ("q35", "q35p"):
        x = {"ar": 1.0, "chain16": 2.7, "chain24": 2.8, "dforktree": 2.7, "dspruce_chain16": 3.2, "dspruce_chain32": 3.2,
             "dspruce31": 3.4, "dspruce63": 3.6}.get(e["cfg"], 3.0)
        ar_min = 194 if e["target"] == "q35" else 37
        return 5 + len(args.temps) * ar_min / x
    m = 4.0
    nT = len(args.temps)
    if "b1" in e["parts"]:
        m += nT * (37 if ar else 10) * len(args.benches) / 8
    if "sweep" in e["parts"]:
        frac = len(concs(e, args)) / 6
        m += nT * (33 if ar else (12 if e["cfg"].endswith("7") and not e["cfg"].startswith("chain") else 9)) * frac
    return m * ((1.5 if ar else 1.2) if e["target"] == "8b" else 1.0)


def log(msg):
    print(f"[sglang_table] {time.strftime('%F %T')} {msg}", flush=True)


def run_entry(e, gpu, args, deadline):
    cfg, target = e["cfg"], e["target"]
    env_x, la = cfg_args(cfg, target, args.code, e["impl"] or args.beam_impl)
    if args.timing and cfg != "ar":
        env_x["SGLANG_DFLASH_DDTREE_TIMING"] = str(args.timing)
    tag = entry_tag(e)
    od = os.path.join(args.out, target, tag)
    os.makedirs(od, exist_ok=True)
    jobs = []                                           # (out json, client args, T)
    q35 = target in ("q35", "q35p")
    model = hub("Qwen/Qwen3.5-4B") if q35 else hub(f"Qwen/Qwen3-{target.upper()}")
    # Qwen3.5-4B: thinking on, at most 4096 new tokens (the HF tables' protocol for the thinking target)
    gen = ["--max-new-tokens", "4096", "--thinking"] if q35 else ["--max-new-tokens", "2048"]
    # q35p: the Qwen3.5 table in DForkTree's Table 1 setting (no thinking, 2048 new tokens, its 7 benchmarks:
    # no AIME25); --q35-protocol paper gives the same setting under the target name q35 (the gate jobs)
    paper = target == "q35p" or (target == "q35" and args.q35_protocol == "paper")
    benches = [bn for bn in args.benches if not (target == "q35p" and bn == "aime25")]
    if paper:
        gen = ["--max-new-tokens", "2048"]
    for T in args.temps:
        if "b1" in e["parts"]:
            for bn in benches:
                pj = os.path.join(ARGS.prompts_dir, f"{bn}.json")
                extra = ["--num-prompts", str(args.limit)] if args.limit else []
                jobs.append((f"{od}/b1.{bn}.t{T}.json", ["--prompts-json", pj, "--concurrency", "1", "--prefill-probe"]
                             + extra, T))
        if "sweep" in e["parts"]:
            for c in concs(e, args):
                jobs.append((f"{od}/sweep.c{c}.t{T}.json", ["--prompts-file", args.sweep_file, "--num-prompts",
                                                             str(args.sweep_n), "--concurrency", str(c)], T))
    jobs = [j for j in jobs if not os.path.exists(j[0])]
    if not jobs:
        log(f"g{gpu} {target}/{tag}: all done")
        return
    if deadline - time.time() < 900:
        log(f"g{gpu} {target}/{tag}: no time left to start ({len(jobs)} runs)")
        return
    port = 30000 + 1000 * gpu
    env_x = dict(env_x)
    spec_extra = env_x.pop("_EXTRA", "").split()
    env_x.setdefault("SGLANG_PLUGINS", PLUGINS)        # only DForkTree-engine configurations load more plugins
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TRITON_CACHE_DIR=f"/tmp/triton_sgt_{os.getpid()}_g{gpu}",
               **env_x)
    extra = ["--attention-backend", "flashinfer"] + spec_extra
    if e["fp8"]:
        extra += ["--speculative-draft-model-quantization", "w8a8_fp8"]
    extra += args.server_extra.split()
    slog = open(f"{od}/server.log", "a")
    cmd = ["bash", f"{ARGS.mfd_sglang}/launch_server.sh", "--model", model, "--port", str(port), *la, "--", *extra]
    log(f"g{gpu} {target}/{tag}: start server ({len(jobs)} runs, est {est_min(e, args):.0f} min): {' '.join(cmd[2:])}")
    srv = subprocess.Popen(cmd, env=env, stdout=slog, stderr=subprocess.STDOUT)
    t0 = time.time()
    import urllib.request
    while True:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
            break
        except Exception:  # noqa: BLE001
            if srv.poll() is not None or time.time() - t0 > 1200:
                log(f"g{gpu} {target}/{tag}: server did not come up ({time.time() - t0:.0f} s)")
                srv.kill()
                return
            time.sleep(10)
    log(f"g{gpu} {target}/{tag}: server up after {time.time() - t0:.0f} s")
    try:
        for out, ca, T in jobs:
            left = deadline - time.time() - 60
            if left < 120:
                log(f"g{gpu} {target}/{tag}: no time left")
                break
            cmd = [sys.executable, f"{HERE}/bench_client.py", "--url", f"http://127.0.0.1:{port}", "--model", model,
                   "--temperature", str(T), *gen, "--out", out, *ca]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=left)
            except subprocess.TimeoutExpired:
                log(f"g{gpu} {target}/{tag}: {os.path.basename(out)} cut at the deadline")
                break
            last = (r.stdout.strip().splitlines() or [""])[0][:160]
            log(f"g{gpu} {target}/{tag}: {os.path.basename(out)} exit {r.returncode} {last}")
            if r.returncode != 0:
                open(out + ".err", "w").write(r.stdout + r.stderr)
    finally:
        srv.terminate()
        try:
            srv.wait(60)
        except subprocess.TimeoutExpired:
            srv.kill()
        time.sleep(5)
    log(f"g{gpu} {target}/{tag}: done after {(time.time() - t0) / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, help="entries <target>/<cfg>[@impl][+fp8]=<parts> (see the module note)")
    ap.add_argument("--temps", default="0,1")
    ap.add_argument("--benches", default=",".join(BENCH))
    ap.add_argument("--conc", default=",".join(map(str, CONC)))
    ap.add_argument("--limit", type=int, default=0, help="batch-1 part: prompts per benchmark (smoke)")
    ap.add_argument("--sweep-n", type=int, default=320, help="sweep part: requests (MFD: 320)")
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--deadline", default="")
    ap.add_argument("--code", default=ROOT, help="the DSpruce repository root (put on sys.path by the server)")
    ap.add_argument("--beam-impl", default="11", help="DSPRUCE_BEAM_IMPL for the DSpruce tree (paper: 11)")
    ap.add_argument("--mfd-sglang", required=True, help="MFD repository: inference/sglang (launch_server.sh, configs, vocab)")
    ap.add_argument("--dforktree", default="", help="DForkTree repository (its n-gram table; dforktree rows)")
    ap.add_argument("--models", default="", help="local model copies <dir>/<org>/<name> (default: Hugging Face ids)")
    ap.add_argument("--prompts-dir", default=os.path.join(ROOT, "data/bench_mfd"), help="eval/dump_mfd_prompts.py output")
    ap.add_argument("--dspruce-4b", default="")
    ap.add_argument("--dspruce-8b", default="")
    ap.add_argument("--dspruce-q35", default="")
    ap.add_argument("--server-extra", default="", help="extra sglang.launch_server arguments (debug runs)")
    ap.add_argument("--q35-protocol", default="table", choices=["table", "paper"],
                    help="Qwen3.5: table = thinking, 4096 new tokens; paper = DForkTree's Table 1 (no thinking, 2048)")
    ap.add_argument("--timing", type=int, default=0, help="MFD's DDTree stage timer every N rounds (0 = off)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/sglang"))
    ap.add_argument("--dry-run", action="store_true", help="print the GPU assignment and estimates only")
    args = ap.parse_args()
    global ARGS
    ARGS = args
    args.temps = [float(t) if "." in t else int(t) for t in args.temps.split(",")]
    args.benches = args.benches.split(",")
    args.conc = [int(c) for c in args.conc.split(",")]
    deadline = time.mktime(time.strptime(args.deadline, "%Y-%m-%d %H:%M:%S")) if args.deadline else time.time() + 86400
    entries = [parse_entry(s, args) for s in args.plan.split(",") if s]
    args.sweep_file = os.path.join(args.out, "sweep320.json")
    os.makedirs(args.out, exist_ok=True)
    if not os.path.exists(args.sweep_file):
        # 320 requests: one prompt of every benchmark in turn (AIME25 has 30, so the others give 41-42 each)
        lists = [json.load(open(os.path.join(args.prompts_dir, f"{bn}.json")))["first"] for bn in BENCH]
        out, i = [], 0
        while len(out) < 320 and any(i < len(l) for l in lists):
            out += [l[i] for l in lists if i < len(l)][: 320 - len(out)]
            i += 1
        json.dump(out, open(args.sweep_file, "w"))
    gpus = [int(g) for g in args.gpus.split(",")]
    queues, load = {g: [] for g in gpus}, {g: 0.0 for g in gpus}
    for e in sorted(entries, key=lambda e: -est_min(e, args)):              # longest first to the least loaded GPU
        g = min(gpus, key=lambda g: load[g])
        queues[g].append(e)
        load[g] += est_min(e, args)
    log(f"{len(entries)} entries, code {args.code}, beam impl {args.beam_impl}; estimated GPU minutes "
        + ", ".join(f"g{g} {load[g]:.0f}" for g in gpus))
    for g in gpus:
        log(f"  g{g}: " + " ".join(f"{e['target']}/{entry_tag(e)}={'.'.join(e['parts'])}" for e in queues[g]))
    if args.dry_run:
        return
    th = [threading.Thread(target=lambda g=g, q=q: [run_entry(e, g, args, deadline) for e in q]) for g, q in queues.items()]
    for t in th:
        t.start()
    for t in th:
        t.join()
    log("done")


if __name__ == "__main__":
    main()
