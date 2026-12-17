"""Trains an encoder on MS MARCO: python -m colbert.train --kind late --out runs/late --steps 22000"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from pathlib import Path

import torch

from .data import load_triples
from .model import Encoder, maxsim


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--kind", choices=("late", "single"), default="late")
    p.add_argument("--steps", type=int, default=22_000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--shards", type=int, default=18)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def batch_loss(model, queries, docs):
    """docs holds the relevant passages first, then the hard negatives, in query order.

    Each query has to pick its own passage out of every passage in the batch. The paper compares it
    with one negative only. Reusing the others costs nothing and needs far fewer steps.
    """
    q, _ = model.encode(*queries, query=True)
    d, keep = model.encode(*docs, query=False)
    scores = maxsim(q, d, keep)
    target = torch.arange(len(q), device=scores.device)
    return torch.nn.functional.cross_entropy(scores, target), (scores.argmax(1) == target).float().mean()


def batches(model, triples, size, steps):
    """Tokenizes in a second thread, so the GPU does not have to wait."""
    ready = queue.Queue(maxsize=16)

    def work():
        try:
            for s in range(steps):
                rows = [triples[(s * size + i) % len(triples)] for i in range(size)]
                ready.put((model.tokenize([r[0] for r in rows], True),
                           model.tokenize([r[1] for r in rows] + [r[2] for r in rows], False)))
        except Exception as error:  # hand it to the main thread, which would otherwise wait for ever
            ready.put(error)

    threading.Thread(target=work, daemon=True).start()
    for _ in range(steps):
        item = ready.get()
        if isinstance(item, Exception):
            raise item
        yield item


def train(args, model=None, triples=None):
    torch.manual_seed(args.seed)
    model = (model or Encoder.pretrained(kind=args.kind)).to(args.device).train()
    triples = triples or load_triples(range(args.shards), seed=args.seed)
    cuda = args.device.startswith("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, fused=cuda)
    plan = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / args.warmup, max(0.0, (args.steps - s) / max(1, args.steps - args.warmup))))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    print(f"{args.kind}: {len(triples)} triples, {args.steps} steps of {args.batch}", flush=True)
    log, recent, start = [], [], time.time()
    for step, (queries, docs) in enumerate(batches(model, triples, args.batch, args.steps), 1):
        queries, docs = ([t.to(args.device, non_blocking=True) for t in part] for part in (queries, docs))
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            loss, right = batch_loss(model, queries, docs)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        plan.step()
        opt.zero_grad(set_to_none=True)
        recent.append(torch.stack([loss.detach(), right]))
        if step % 100 == 0 or step == args.steps:
            loss, right = torch.stack(recent).mean(0).tolist()
            recent = []
            log.append(dict(step=step, loss=loss, right=right, minutes=(time.time() - start) / 60))
            if step % 1000 == 0 or step == args.steps:
                print(f"step {step:6d}  loss {loss:.4f}  right {right:.3f}  {log[-1]['minutes']:.1f} min", flush=True)
    model.eval().save(args.out)
    (Path(args.out) / "log.json").write_text(json.dumps(dict(args=vars(args), log=log)))
    return model, log


if __name__ == "__main__":
    train(parser().parse_args())
