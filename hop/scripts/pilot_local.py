#!/usr/bin/env python3
"""Run a local Hugging Face model on the pilot items (GPU). Same prompts and answer files as pilot_eval.py.

    python3 pilot_local.py --items pilot/items_*.jsonl --model Qwen/Qwen2.5-7B-Instruct --out pilot/answers

The answer is the option letter with the highest next-token probability, as in VAGUE-Page's probe, so a small model
cannot fail by writing prose. Text models load as causal language models; vision-language models
load through their processor and are given text only. Answers already on disk are skipped.
"""
import argparse
import glob
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_eval import conditions_for, prompt  # noqa: E402

LETTERS = "ABCDEF"


def load(model_id, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = dict(torch_dtype=getattr(torch, dtype), device_map="auto" if torch.cuda.is_available() else None)
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        render = lambda text: tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,  # noqa: E731
                                                      add_generation_prompt=True)
    except Exception as e:                               # noqa: BLE001  a vision-language model
        print(f"not a plain text model ({str(e)[:80]}); loading it as a vision-language model")
        from transformers import AutoModelForImageTextToText, AutoProcessor
        proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(model_id, trust_remote_code=True, **kw)
        tok = proc.tokenizer
        render = lambda text: proc.apply_chat_template(  # noqa: E731
            [{"role": "user", "content": [{"type": "text", "text": text}]}], tokenize=False, add_generation_prompt=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ids = []
    for L in LETTERS:                                    # the letter as the model would write it first
        cand = [tok.encode(x, add_special_tokens=False) for x in (L, " " + L)]
        ids.append([c[0] for c in cand if len(c) == 1] or [cand[0][0]])
    return tok, model.eval(), render, ids



def clean_lines(path):
    """Records already on disk; a last line cut off by a time limit is dropped and the file rewritten without it."""
    if not os.path.exists(path):
        return []
    good, bad = [], 0
    for l in open(path, encoding="utf-8"):
        try:
            good.append(json.loads(l))
        except ValueError:
            bad += 1
    if bad:
        with open(path, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in good)
        print(f"dropped {bad} cut-off line(s) from {path}")
    return good

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16" if torch.cuda.is_available() else "float32")
    ap.add_argument("--max-length", type=int, default=3072)
    ap.add_argument("--conds", default="", help="ask only these conditions, comma separated (VAGUE-Large: closed,p12,pool)")
    ap.add_argument("--save-scores", action="store_true",
                    help="also write the log-probability of every option letter (field sc): forced choice and confidence")
    a = ap.parse_args()
    items = [json.loads(l) for p in sorted(sum((glob.glob(x) for x in a.items), [])) for l in open(p, encoding="utf-8")]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, re.sub(r"[^A-Za-z0-9._-]", "_", a.model.rstrip("/").split("/")[-1]) + ".jsonl")
    done = set()
    if os.path.exists(path):
        done = {(r["id"], r["cond"]) for r in clean_lines(path)}
    keep = {c.strip() for c in a.conds.split(",") if c.strip()}
    todo = [(it, c) for it in items for c in conditions_for(it) if (it["id"], c) not in done and (not keep or c in keep)]
    name = a.model.rstrip("/").split("/")[-1]
    print(f"{name}: {len(items)} items, {len(todo)} questions to ask ({len(done)} already answered)", flush=True)
    if not todo:
        return
    tok, model, render, ids = load(a.model, a.dtype)
    todo.sort(key=lambda j: (j[1].startswith("open_"), len(prompt(*j))))   # one kind per batch, similar lengths together
    with open(path, "a", encoding="utf-8") as fh:
        n_mc = sum(1 for j in todo if not j[1].startswith("open_"))
        starts = list(range(0, n_mc, a.batch)) + list(range(n_mc, len(todo), a.batch))
        for i in starts:
            chunk = todo[i:min(i + a.batch, n_mc if i < n_mc else len(todo))]
            enc = tok([render(prompt(it, c)) for it, c in chunk], return_tensors="pt", padding=True, truncation=True,
                      max_length=a.max_length, add_special_tokens=False).to(model.device)
            enc.pop("token_type_ids", None)
            if chunk[0][1].startswith("open_"):          # open-ended: write a short answer
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id)
                for (it, c), g in zip(chunk, gen):
                    rep = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip().split("\n")[0]
                    fh.write(json.dumps({"id": it["id"], "cond": c, "model": name, "reply": rep[:200], "pick": ""}) + "\n")
                fh.flush()
                continue
            with torch.no_grad():
                lp = torch.log_softmax(model(**enc).logits[:, -1, :].float(), dim=-1)
            for (it, c), row in zip(chunk, lp):
                sc = [max(row[j].item() for j in js) for js in ids][:len(it["options"])]
                pick = LETTERS[max(range(len(sc)), key=lambda k: sc[k])]
                row_out = {"id": it["id"], "cond": c, "model": name, "reply": "logits", "pick": pick}
                if a.save_scores:
                    row_out["sc"] = [round(x, 4) for x in sc]
                fh.write(json.dumps(row_out) + "\n")
            fh.flush()
            if (i // a.batch) % 25 == 0:
                print(f"  {i + len(chunk)}/{len(todo)}", flush=True)
    print(f"answers in {path}")


if __name__ == "__main__":
    main()
