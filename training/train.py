"""Train a DSpruce drafter (dspruce/head.py) on target-regenerated data, the target frozen (paper Sec. 4.5).

  torchrun --nproc_per_node 4 training/train.py --target Qwen/Qwen3-4B --dflash z-lab/Qwen3-4B-DFlash-b16 \
      --data data/regen/qwen3-4b --out runs/qwen3-4b --block-size 32 --gamma 14 --train-body --epochs 2 ...
(the paper's full commands: scripts/train_*.sh).  By default only the head parameters train; the target and the DFlash body are frozen (the body is not saved, the
checkpoint names its directory).  --train-body also trains the body, initialised from the public checkpoint (fp32
master weights, bf16 autocast, its own learning rate --body-lr, same schedule; the checkpoint then holds "body").
Resume from <out>/latest.pt (rerun the same command), deadline stop, epoch checkpoints and epoch_val.jsonl.  Schedule: DFlash's recipe (AdamW, warmup 4 %, cosine to 0, clip 1.0 over all trained weights).
--fit-deadline: after the first 60 steps of a fresh run, shorten the schedule (cosine length) if the measured step
time would not reach its end before the deadline, so the run ends at the end of its schedule, not cut mid-way.
Validation logs the base (= the current body alone; = DFlash at step 0 and when the body is frozen) and head metrics on
the same blocks: top-1 agreement with the target's argmax (position 1 and mean) and the mean leading run of agreements
("lead", a teacher-forced proxy of accepted drafts).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dspruce.head import DSpruceHead, dspruce_loss, hs_layers, load_dflash, save_head  # noqa: E402
from dspruce.train_utils import build_cache, collate, load_target, make_batches, phase_timer, sample_anchors  # noqa: E402


@torch.no_grad()
def target_feats(model, x, attn, layers):
    out = model.model(input_ids=x, attention_mask=attn, output_hidden_states=True, use_cache=False)
    return torch.cat([out.hidden_states[i] for i in layers], -1), out.last_hidden_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--dflash", required=True, help="public DFlash checkpoint directory (frozen body)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--r", type=int, default=256)
    ap.add_argument("--m", type=int, default=128)
    ap.add_argument("--res-table", action="store_true",
                    help="add free per-token correction rows W_res [V, r] (zero init) to E_out U")
    ap.add_argument("--kl-topk", type=int, default=512)
    ap.add_argument("--gamma", type=float, default=7.0, help="position decay of the loss, w_j = exp(-(j-1)/gamma)")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--val-rows", type=int, default=512)
    ap.add_argument("--token-budget", type=int, default=16384)
    ap.add_argument("--anchor-stride", type=int, default=6)
    ap.add_argument("--max-blocks", type=int, default=256, help="blocks per micro-batch per GPU")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=float, default=0.04)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    ap.add_argument("--fit-deadline", action="store_true")
    ap.add_argument("--train-body", action="store_true")
    ap.add_argument("--body-lr", type=float, default=1e-4)
    ap.add_argument("--block-chunk", type=int, default=0,
                    help="run the blocks of a micro-batch through body + loss in chunks of this many blocks and "
                         "accumulate the gradient (same update, less memory); 0 = all at once")
    ap.add_argument("--block-size", type=int, default=0,
                    help="block length (known token + K drafts) instead of the checkpoint's (z-lab: 16); 0 = keep")
    ap.add_argument("--min-step0-lead", type=float, default=0.0,
                    help="stop before training if the step-0 val lead of the public body is below this (a broken load "
                         "or feature mismatch shows up as a lead near 0); 0 = no check")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wandb-project", default="")
    ap.add_argument("--wandb-name", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ddp = "RANK" in os.environ
    cache_path = os.path.join(args.data, f"tok_cache_{args.max_len}.pt")
    if ddp and not os.path.exists(cache_path):
        raise SystemExit(f"{cache_path} missing: build it first with build_cache.py (CPU node)")
    if ddp:
        dist.init_process_group("nccl" if args.device == "cuda" else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local = 0, 1, 0
    device = torch.device(f"cuda:{local}") if args.device == "cuda" else torch.device("cpu")
    if args.device == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    log = (lambda rec: print(json.dumps(rec), flush=True)) if rank == 0 else (lambda rec: None)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.target)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|im_end|>")
    if rank == 0 and not os.path.exists(cache_path):
        build_cache(args.data, tok, cache_path, args.max_len)
    if ddp:
        dist.barrier()
    cache = torch.load(cache_path)
    n = len(cache["starts"])
    if args.max_rows:
        n = min(n, args.max_rows)
    lengths = (cache["offs"][1:] - cache["offs"][:-1]).tolist()
    val_idx = list(range(n - args.val_rows, n))
    train_idx = list(range(0, n - args.val_rows))

    model, cfg = load_target(args.target, device)
    body, mask_id = load_dflash(args.dflash, device, dtype=torch.float32 if args.train_body else None)
    if args.block_size:                 # the body has no block-length parameter: only the block layout changes
        body.block_size = body.config.block_size = args.block_size
    layers = hs_layers(body)
    K = body.block_size - 1
    embed = model.get_input_embeddings()
    E_out = model.get_output_embeddings().weight.detach()
    V = E_out.shape[0]
    head = DSpruceHead("RF", body.config.hidden_size, V, K, args.r, args.m, res=args.res_table).to(device)
    wrap = (lambda mod: torch.nn.parallel.DistributedDataParallel(
        mod, device_ids=[local] if args.device == "cuda" else None)) if ddp else (lambda mod: mod)
    net = wrap(head)
    bnet = body
    groups = []
    for mod, lr0 in ((head, args.lr),) + (((body, args.body_lr),) if args.train_body else ()):
        groups.append({"params": [p for p in mod.parameters() if p.ndim >= 2], "weight_decay": args.wd, "base_lr": lr0})
        groups.append({"params": [p for p in mod.parameters() if p.ndim < 2], "weight_decay": 0.0, "base_lr": lr0})
    if args.train_body:
        body.train().requires_grad_(True)
        bnet = wrap(body)
    trained = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), fused=args.device == "cuda")

    per_epoch = len(make_batches(lengths, train_idx, args.token_budget, args.seed)) // world
    total = max(1, int(per_epoch * args.epochs))
    if args.max_steps:
        total = min(total, args.max_steps)
    warm = max(1, int(total * args.warmup))

    def lr_at(s, base=None):
        base = args.lr if base is None else base
        if s < warm:
            return base * s / warm
        return base * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm))))

    step, ckpt, fitted = 0, os.path.join(args.out, "latest.pt"), None
    if os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=device)
        head.load_state_dict(st["head"])
        if args.train_body:
            body.load_state_dict(st["body"])
        opt.load_state_dict(st["opt"])
        step = st["step"]
        fitted = st.get("total_fit")                      # a schedule shortened by --fit-deadline stays short
        if fitted:
            total = min(total, fitted)
        log({"event": "resume", "step": step, "total": total})
    else:
        log({"event": "start", "params": sum(p.numel() for p in trained), "layers": layers, "K": K,
             "train_rows": len(train_idx), "steps": total, "per_epoch": per_epoch, "args": vars(args)})
    run = None
    if rank == 0 and args.wandb_project:
        import wandb
        name = args.wandb_name or os.path.basename(args.out)
        run = wandb.init(project=args.wandb_project, name=name, id=name.replace("/", "-"), resume="allow",
                         config={**vars(args), "layers": layers, "K": K})

    def save(tag="latest"):
        if rank == 0:
            save_head(os.path.join(args.out, f"{tag}.pt"), head, opt, step, vars(args), args.dflash, layers,
                      extra={"total_fit": fitted}, body=body if args.train_body else None)
        if ddp:
            dist.barrier()

    def micro(items, gen):
        x, attn, lens, st = collate(cache, items, pad_id, device)
        an = sample_anchors(lens, st, K, args.anchor_stride, args.max_blocks, gen, device)
        feats, last = target_feats(model, x, attn, layers)
        return x, an, feats, last

    @torch.no_grad()
    def evaluate():
        head.eval()
        body.eval()
        gen = torch.Generator().manual_seed(1234)
        agg, cnt = {}, 0
        for items in make_batches(lengths, val_idx, args.token_budget, 999)[rank::world]:
            x, an, feats, last = micro(items, gen)
            if an is None:
                continue
            nb = len(an[0])
            ch = args.block_chunk if args.block_chunk and nb > args.block_chunk else nb
            parts = {}
            for idx in torch.arange(nb, device=an[0].device).split(ch):      # same blocks, chunked (block_chunk)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    _, p_c = dspruce_loss(head, body, feats, last, x, an[0][idx], an[1][idx], mask_id, embed,
                                            E_out, args.kl_topk, args.gamma)
                for kk, v in p_c.items():
                    parts[kk] = parts.get(kk, 0.0) + (v if kk == "blocks" else v * len(idx) / nb)
            for kk, v in parts.items():
                agg[kk] = agg.get(kk, 0.0) + v
            cnt += 1
        head.train()
        if args.train_body:
            body.train()
        t = torch.tensor([cnt] + [agg.get(kk, 0.0) for kk in sorted(agg)], device=device, dtype=torch.float64)
        if ddp and agg:
            dist.all_reduce(t)
        return {f"val/{kk}": float(t[i + 1] / max(t[0], 1)) for i, kk in enumerate(sorted(agg))}

    gen = torch.Generator().manual_seed(args.seed * 1000 + rank + 7919 * step)   # resume: fresh anchor draws
    head.train()
    t0, tok_seen, epoch = time.time(), 0, step // max(per_epoch, 1)
    if step == 0:
        ev = evaluate()                                    # step 0: head == DFlash (U = 0), base == head
        log({"event": "val", "step": 0, **ev})
        if run is not None:
            run.log(ev, step=0)
        lead0 = ev.get("val/RF/lead_base", 0.0)
        if args.min_step0_lead and lead0 < args.min_step0_lead:
            log({"event": "abort", "reason": f"step-0 lead {lead0:.3f} < --min-step0-lead {args.min_step0_lead}"})
            if run is not None:
                run.finish()
            if ddp:
                dist.destroy_process_group()
            raise SystemExit(6)
    done = step >= total
    fit_at = step + 60 if (args.fit_deadline and args.deadline_epoch and step == 0) else -1
    t_fit = None
    while not done:
        batches = make_batches(lengths, train_idx, args.token_budget, args.seed + epoch)[rank::world][:per_epoch]
        for items in batches[step - epoch * per_epoch:]:
            x, an, feats, last = micro(items, gen)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, g["base_lr"])
            opt.zero_grad(set_to_none=True)
            if an is None:              # keep DDP in lock-step
                loss, parts = sum(p.sum() for p in trained) * 0.0, {}
                loss.backward()
            elif args.block_chunk and len(an[0]) > args.block_chunk:
                # the same micro-batch (same target pass, same blocks) in chunks of blocks; each chunk's mean loss is
                # weighted by its share of the blocks, so the summed gradient equals the whole micro-batch's;
                # DDP all-reduces once, at the last chunk
                nb = len(an[0])
                chunks = torch.arange(nb, device=an[0].device).split(args.block_chunk)
                loss_v, parts = 0.0, {}
                for ci, idx in enumerate(chunks):
                    with contextlib.ExitStack() as cs:
                        if ddp and ci < len(chunks) - 1:
                            cs.enter_context(net.no_sync())
                            if args.train_body:
                                cs.enter_context(bnet.no_sync())
                        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            l_c, p_c = dspruce_loss(net, bnet, feats, last, x, an[0][idx], an[1][idx], mask_id,
                                                      embed, E_out, args.kl_topk, args.gamma,
                                                      body_grad=args.train_body)
                        wgt = len(idx) / nb
                        (l_c * wgt).backward()
                    loss_v += float(l_c) * wgt
                    for kk, v in p_c.items():
                        parts[kk] = parts.get(kk, 0.0) + (v if kk == "blocks" else v * wgt)
                loss = torch.tensor(loss_v)
            else:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss, parts = dspruce_loss(net, bnet, feats, last, x, an[0], an[1], mask_id, embed, E_out,
                                                 args.kl_topk, args.gamma, body_grad=args.train_body)
                loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(trained, args.clip)
            opt.step()
            step += 1
            tok_seen += int(x.numel())
            if step == 20 and fit_at > 0:
                t_fit = time.time()
            if step == fit_at:          # shorten the cosine so that it ends before the deadline
                sps = (time.time() - t_fit) / (fit_at - 20)
                left = args.deadline_epoch - time.time()
                n_ev = (total - step) // args.eval_every + 1
                t_ev = 60.0 * n_ev                          # rough: one validation pass ~ 1 min
                fit = step + int(max(0.0, left - t_ev) / sps * 0.97)
                fit_t = torch.tensor([float(fit)], device=device)
                if ddp:
                    dist.broadcast(fit_t, 0)
                fit = int(fit_t.item())
                log({"event": "fit_deadline", "sec_per_step": round(sps, 4), "steps_planned": total,
                     "steps_fit": fit, "shortened": fit < total})
                if fit < total:
                    total = fitted = fit
            if step % args.log_every == 0:
                rec = {"event": "train", "step": step, "of": total, "epoch": round(step / max(per_epoch, 1), 4),
                       "loss": float(loss), "grad_norm": float(gn), "lr": lr_at(step),
                       "tok_per_s_rank": round(tok_seen / (time.time() - t0)), **parts}
                log(rec)
                if run is not None:
                    run.log({kk: v for kk, v in rec.items() if kk not in ("event", "of")}, step=step)
            ev = None
            if step % args.eval_every == 0 or step == total:
                ev = evaluate()
                log({"event": "val", "step": step, **ev})
                if run is not None:
                    run.log(ev, step=step)
            if step % max(per_epoch, 1) == 0 or step == total:
                if ev is None:
                    ev = evaluate()
                rec = {"event": "epoch_val", "step": step, "epoch": round(step / max(per_epoch, 1), 4), **ev}
                log(rec)
                if rank == 0:
                    with open(os.path.join(args.out, "epoch_val.jsonl"), "a") as fh:
                        fh.write(json.dumps(rec) + "\n")
            stop = args.deadline_epoch and time.time() >= args.deadline_epoch
            if ddp:
                flag = torch.tensor([1.0 if stop else 0.0], device=device)
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                stop = bool(flag.item())
            if step % args.save_every == 0 or step >= total or stop:
                save()
            if step % max(per_epoch, 1) == 0 and step < total:
                save(f"epoch{step // max(per_epoch, 1)}")
            if step >= total or stop:
                done = True
                break
        epoch += 1
    if step >= total:
        save("final")
        log({"event": "done", "step": step, "seconds": round(time.time() - t0)})
    if run is not None:
        run.finish()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
