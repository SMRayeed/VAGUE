#!/usr/bin/env python3
"""An LLM fine-tuned with LoRA for the three-way evidence-state task (GPU; needs `pip install peft`).

    python3 detect_lora.py --train detect/large.jsonl --test detect/eval.jsonl --setting disjoint \\
        --model Qwen/Qwen2.5-7B-Instruct --tag qwen7b-lora --out detect/pred

The LLM reads the same prompt as the untrained LLM baseline (passage, question, candidates, three lettered choices) and
is trained to put the right letter next: the loss is the cross-entropy of the next token after the prompt, over the
three letters' tokens. Only the LoRA weights are trained. Training examples and settings are those of detect_train.py
(all, disjoint, wikidata); three epochs, and Large's dev split picks the epoch, as for the encoders. Writes <out>/<setting>_<tag>_seed<k>.jsonl.
"""
import argparse
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detect_baselines import THREE  # noqa: E402
from detect_train import LABELS, macro_f1, pick_train, read  # noqa: E402


def text_of(r):
    return THREE.format(p=r["passage"], q=r["question"], c="; ".join(r["candidates"]))


def encode(tok, render, rows, max_len, device):
    enc = tok([render(text_of(r)) for r in rows], return_tensors="pt", padding=True, truncation=True, max_length=max_len,
              add_special_tokens=False).to(device)
    enc.pop("token_type_ids", None)
    return enc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--setting", choices=["all", "disjoint", "wikidata"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dst = os.path.join(a.out, f"{a.setting}_{a.tag}_seed{a.seed}.jsonl")
    if os.path.exists(dst):
        print(f"{dst} exists; nothing to do")
        return
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError:
        raise SystemExit("this step needs the peft package: pip install peft")
    from pilot_local import load
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    pool = pick_train(read(a.train), a.setting)
    train = [r for r in pool if r["split"] != "dev"]
    dev = [r for r in pool if r["split"] == "dev"]
    test = read(a.test)
    tok, model, render, ids = load(a.model, a.dtype)
    tok.truncation_side = "left"                         # a very long prompt loses the start of the passage, never the choices
    letter = torch.tensor([js[0] for js in ids[:len(LABELS)]], device=model.device)      # tokens of A, B, C
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = a.epochs * ((len(train) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / max(1, int(0.05 * steps))) * max(0.0, 1 - k / steps))
    print(f"{a.setting}: {a.model} with LoRA; {len(train):,} train, {len(dev):,} dev, {len(test):,} test examples; {steps} steps", flush=True)

    best, best_state = -1.0, {}

    def predict(rows):
        model.eval()
        out = []
        rows = sorted(rows, key=lambda r: len(r["passage"]))
        with torch.no_grad():
            for i in range(0, len(rows), a.batch * 2):
                chunk = rows[i:i + a.batch * 2]
                lg = model(**encode(tok, render, chunk, a.max_length, model.device)).logits[:, -1, :].float()
                out += [(r, LABELS[int(k)]) for r, k in zip(chunk, lg[:, letter].argmax(dim=-1))]
        return out

    for ep in range(a.epochs):
        model.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        tot = 0.0
        for k, i in enumerate(range(0, len(order), a.batch)):
            chunk = [train[j] for j in order[i:i + a.batch]]
            y = torch.tensor([LABELS.index(r["label"]) for r in chunk], device=model.device)
            lg = model(**encode(tok, render, chunk, a.max_length, model.device)).logits[:, -1, :].float()
            loss = torch.nn.functional.cross_entropy(lg[:, letter], y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            tot += float(loss)
            if k % 50 == 0:
                print(f"  epoch {ep + 1} step {k}/{steps // a.epochs} loss {tot / (k + 1):.3f}", flush=True)
        f1 = macro_f1([(r["label"], p) for r, p in predict(dev)]) if dev else float(ep)
        print(f"  epoch {ep + 1}: dev macro-F1 {f1:.3f}", flush=True)
        if f1 > best:                                    # keep the LoRA weights of the best epoch
            best = f1
            best_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
        torch.cuda.empty_cache()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in best_state:
                p.copy_(best_state[n].to(p.device))
    dev_f1 = best
    pred = predict(test)
    with open(dst, "w", encoding="utf-8") as fh:
        for r, p in pred:
            fh.write(json.dumps({"id": r["id"], "pred": p, "detector": f"trained[{a.tag}]:{a.setting}", "seed": a.seed,
                                 "model": a.model, "train_n": len(train), "dev_f1": round(dev_f1, 4)}) + "\n")
    print(f"dev macro-F1 {dev_f1:.3f}; test macro-F1 {macro_f1([(r['label'], p) for r, p in pred]):.3f}; predictions in {dst}")


if __name__ == "__main__":
    main()
