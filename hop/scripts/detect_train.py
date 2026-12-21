#!/usr/bin/env python3
"""Train a three-way evidence-state detector on VAGUE-Large and test it on VAGUE-Eval (GPU).

    python3 detect_train.py --train detect/large.jsonl --test detect/eval.jsonl --setting disjoint --seed 0 \\
        --model microsoft/deberta-v3-large --out detect/pred

Settings (which Large examples are used for training):
    all         every example of Large (no chain of Eval; bridges may be shared)
    disjoint    only examples that share no bridge with Eval
    wikidata    only Wikidata examples that share no bridge with Eval (tests transfer to the three biological domains)
Large's own dev split picks the epoch. Input: "question  Candidates: a; b; c; d" and the passage. Output: one line per
Eval example with the predicted state, in <out>/<setting>_seed<k>.jsonl. If the model's tokenizer cannot be loaded
(DeBERTa-v3 needs sentencepiece), --fallback is used instead and the choice is printed.
"""
import argparse
import json
import os
import random

import torch

LABELS = ["named", "family", "silent"]


def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def text_a(r):
    return r["question"] + "  Candidates: " + "; ".join(r["candidates"])


def pick_train(rows, setting):
    if setting == "all":
        return rows
    rows = [r for r in rows if not r["shares_eval_bridge"]]
    return [r for r in rows if r["graph"] == "wikidata"] if setting == "wikidata" else rows


def batches(rows, tok, size, max_len, device, shuffle, rng):
    idx = list(range(len(rows)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), size):
        chunk = [rows[j] for j in idx[i:i + size]]
        enc = tok([text_a(r) for r in chunk], [r["passage"] for r in chunk], truncation="only_second", max_length=max_len,
                  padding=True, return_tensors="pt").to(device)
        yield chunk, enc, torch.tensor([LABELS.index(r["label"]) for r in chunk], device=device)


def predict(model, tok, rows, a, device):
    model.eval()
    out = []
    with torch.no_grad():
        for chunk, enc, _y in batches(rows, tok, a.batch * 2, a.max_length, device, False, None):
            p = torch.softmax(model(**enc).logits.float(), dim=-1)
            out += [(r, LABELS[int(q.argmax())], [round(float(x), 4) for x in q]) for r, q in zip(chunk, p)]
    return out


def macro_f1(pairs):
    f = []
    for s in LABELS:
        tp = sum(1 for g, p in pairs if g == s and p == s)
        fp = sum(1 for g, p in pairs if g != s and p == s)
        fn = sum(1 for g, p in pairs if g == s and p != s)
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f) / len(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--setting", choices=["all", "disjoint", "wikidata"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="microsoft/deberta-v3-large")
    ap.add_argument("--fallback", default="FacebookAI/roberta-large", help='used if the tokenizer cannot be loaded; "" to stop instead')
    ap.add_argument("--tag", default="", help="short name of the encoder for a second, third ... detector (deberta, modernbert, "
                                              "reranker); empty for the first detector")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-length", type=int, default=512)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dst = os.path.join(a.out, f"{a.setting}_{a.tag}_seed{a.seed}.jsonl" if a.tag else f"{a.setting}_seed{a.seed}.jsonl")
    detector = f"trained[{a.tag}]:{a.setting}" if a.tag else f"trained:{a.setting}"
    if os.path.exists(dst):
        print(f"{dst} exists; nothing to do")
        return
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    large, test = read(a.train), read(a.test)
    pool = pick_train(large, a.setting)
    train = [r for r in pool if r["split"] != "dev"]
    dev = [r for r in pool if r["split"] == "dev"]
    if len(train) < 50 or not dev:
        raise SystemExit(f"too few training examples for setting {a.setting}: {len(train)} train, {len(dev)} dev")
    name = a.model
    try:
        tok = AutoTokenizer.from_pretrained(name)
    except Exception as e:                               # noqa: BLE001
        if not a.fallback:
            raise SystemExit(f"cannot load the tokenizer of {name}: {str(e)[:300]}\n"
                             "DeBERTa-v3 needs: pip install sentencepiece protobuf; ModernBERT needs transformers 4.48 or later")
        print(f"cannot load the tokenizer of {name} ({str(e)[:120]}); using {a.fallback}")
        name = a.fallback
        tok = AutoTokenizer.from_pretrained(name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=len(LABELS),
                                                               ignore_mismatched_sizes=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(train) + a.batch - 1) // a.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    print(f"{a.setting} seed {a.seed}: {name}; {len(train):,} train, {len(dev):,} dev, {len(test):,} test examples", flush=True)
    best, best_state = -1.0, None
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for k, (_c, enc, y) in enumerate(batches(train, tok, a.batch, a.max_length, device, True, rng)):
            loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            tot += float(loss)
            if k % 100 == 0:
                print(f"  epoch {ep + 1} step {k} loss {tot / (k + 1):.3f}", flush=True)
        f1 = macro_f1([(r["label"], p) for r, p, _q in predict(model, tok, dev, a, device)])
        print(f"  epoch {ep + 1}: dev macro-F1 {f1:.3f}", flush=True)
        if f1 > best:
            best, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    pred = predict(model, tok, test, a, device)
    with open(dst, "w", encoding="utf-8") as fh:
        for r, p, q in pred:
            fh.write(json.dumps({"id": r["id"], "pred": p, "probs": q, "detector": detector, "seed": a.seed,
                                 "model": name, "train_n": len(train), "dev_f1": round(best, 4)}) + "\n")
    print(f"test macro-F1 {macro_f1([(r['label'], p) for r, p, _q in pred]):.3f}; predictions in {dst}")


if __name__ == "__main__":
    main()
