#!/usr/bin/env python3
"""Reasoning models on a fixed subset: the model thinks, writes its answer, and the letter is read from that answer.

    python3 pilot_reason.py --items "full/items_*.jsonl" --model Qwen/Qwen3-8B --modes think nothink --out full/answers_reason

The subset (about 1,340 questions):
    main items marked for the robustness check (first hop named; second hop named, family only or silent),
        asked with both passages (condition p12);
    every first-hop item, asked with the four candidates' passages (condition pool).
Prompts are those of pilot_eval.py. Each mode is written as its own model, `<name>-think` and `<name>-nothink`,
so the same weights are compared with and without thinking.

    think     Qwen3's thinking mode (enable_thinking=True), sampled as Qwen recommends (temperature 0.6, top_p 0.95,
              top_k 20), up to --max-think new tokens. A model that never stops thinking is given "</think>" and
              its answer is the option letter with the highest next-token probability (recorded as truncated).
    nothink   the same model with thinking turned off, greedy, up to 64 new tokens.
Models that always think (DeepSeek-R1 distills) take the think mode only.

The letter is read from the text after the thinking: "the answer is X", "X." or "X)" at the start, a lone letter,
or an option's text. Answers without a letter are kept with an empty pick and reported as "no letter".
Answers already on disk are skipped, so a job that hits its time limit continues where it stopped.
`--engine vllm` uses vLLM when it is installed (much faster); the default is Hugging Face generate.
`--model fake` writes made-up answers for tests.
"""
import argparse
import glob
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_eval import prompt  # noqa: E402

LETTERS = "ABCDEF"
THINK_END = "</think>"


def subset(items):
    out = []
    for it in items:
        if it.get("kind") == "hop1":
            out.append((it, "pool"))
        elif "robust" in it:
            out.append((it, "p12"))
    return out


def read_letter(text, options):
    """The option letter in a written answer, or '' when there is none."""
    t = text.split(THINK_END)[-1].strip()
    t = re.sub(r"[*_`#]", "", t)
    n = len(options)
    pats = [r"answer\s*(?:is|:)?\s*\(?([A-F])\)?\b", r"^\(?([A-F])\)?(?:[.):]|\s*$)", r"\boption\s+\(?([A-F])\)?\b",
            r"^\s*([A-F])\s*$"]
    for p in pats:
        m = re.search(p, t, re.I | re.M) if "answer" in p or "option" in p else re.search(p, t, re.M)
        if m and LETTERS.index(m.group(1).upper()) < n:
            return m.group(1).upper()
    low = t.lower()
    hits = [k for k, o in enumerate(options) if o.lower() in low]
    if len(hits) == 1:
        return LETTERS[hits[0]]
    lone = re.findall(r"(?<![A-Za-z])([A-F])(?![A-Za-z])", t)
    lone = [x for x in lone if LETTERS.index(x) < n]
    return lone[-1] if lone else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", nargs="+", default=["think", "nothink"], choices=["think", "nothink"])
    ap.add_argument("--max-think", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--engine", default="hf", choices=["hf", "vllm"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (tests)")
    a = ap.parse_args()
    items = [json.loads(l) for p in sorted(sum((glob.glob(x) for x in a.items), [])) for l in open(p, encoding="utf-8")]
    jobs = subset(items)
    if a.limit:
        jobs = jobs[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    base = a.model.rstrip("/").split("/")[-1]
    always_thinks = "r1" in base.lower() and "distill" in base.lower()
    modes = ["think"] if always_thinks else a.modes
    print(f"{base}: {len(jobs)} questions in the subset, modes {modes}", flush=True)

    engine = None
    for mode in modes:
        name = f"{base}-{mode}"
        path = os.path.join(a.out, re.sub(r"[^A-Za-z0-9._-]", "_", name) + ".jsonl")
        done = set()
        if os.path.exists(path):
            done = {(r["id"], r["cond"]) for r in map(json.loads, open(path, encoding="utf-8"))}
        todo = [(it, c) for it, c in jobs if (it["id"], c) not in done]
        print(f"  {name}: {len(todo)} to ask ({len(done)} already answered)", flush=True)
        if not todo:
            continue
        if a.model == "fake":
            rng = random.Random(f"{a.seed}-{mode}")
            with open(path, "a", encoding="utf-8") as fh:
                for it, c in todo:
                    L = it["answer"] if rng.random() < (0.8 if it["state_2"] == "named" else 0.4) else rng.choice(LETTERS[:len(it["options"])])
                    txt = (f"<think>{'hmm ' * rng.randint(5, 50)}</think>\n\nThe answer is {L}." if mode == "think"
                           else f"{L}. {it['options'][LETTERS.index(L)]}")
                    fh.write(json.dumps({"id": it["id"], "cond": c, "model": name, "reply": txt.split(THINK_END)[-1].strip()[:200],
                                         "pick": read_letter(txt, it["options"]),
                                         "think_tokens": len(txt.split(THINK_END)[0].split()) if mode == "think" else 0,
                                         "truncated": False}) + "\n")
            continue
        if engine is None:
            engine = Engine(a.model, a.engine, a.seed)
        todo.sort(key=lambda j: len(prompt(*j)))
        with open(path, "a", encoding="utf-8") as fh:
            for s in range(0, len(todo), a.batch):
                chunk = todo[s:s + a.batch]
                outs = engine.answer([prompt(it, c) for it, c in chunk], mode, a.max_think)
                for (it, c), (txt, ntok, trunc, forced) in zip(chunk, outs):
                    n = len(it["options"])
                    pick = LETTERS[max(range(n), key=lambda k: forced[k])] if trunc else read_letter(txt, it["options"])
                    fh.write(json.dumps({"id": it["id"], "cond": c, "model": name,
                                         "reply": txt.split(THINK_END)[-1].strip()[:200], "pick": pick,
                                         "think_tokens": ntok, "truncated": trunc}) + "\n")
                fh.flush()
                print(f"    {min(s + a.batch, len(todo))}/{len(todo)}", flush=True)
        print(f"  answers in {path}", flush=True)


class Engine:
    def __init__(self, model_id, kind, seed):
        import torch
        from transformers import AutoTokenizer
        self.torch, self.kind, self.seed = torch, kind, seed
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.letter_ids = []
        for L in LETTERS:
            cand = [self.tok.encode(x, add_special_tokens=False) for x in (L, " " + L)]
            self.letter_ids.append([c[0] for c in cand if len(c) == 1] or [cand[0][0]])
        if kind == "vllm":
            from vllm import LLM
            self.llm = LLM(model=model_id, tensor_parallel_size=max(1, torch.cuda.device_count()), seed=seed,
                           dtype="bfloat16", max_model_len=12288)
        if kind == "hf":
            from transformers import AutoModelForCausalLM
            self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto").eval()
        else:
            self.model = None                             # loaded only if a forced answer is needed
        self.model_id = model_id

    def render(self, text, mode):
        msgs = [{"role": "user", "content": text}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=(mode == "think"))
        except TypeError:                                 # a template without the switch
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def answer(self, prompts, mode, max_think):
        """[(full generated text, thinking tokens, truncated, forced letter)] per prompt."""
        rendered = [self.render(p, mode) for p in prompts]
        limit = max_think + 64 if mode == "think" else 64
        texts, lens = self._generate(rendered, mode, limit)
        out = []
        for r, t, n in zip(rendered, texts, lens):
            if mode == "think" and THINK_END not in t and "<think>" in (r + t):
                out.append((t, n, True, self._forced(r + t + "\n" + THINK_END + "\n\n")))
            else:
                think = t.split(THINK_END)[0] if THINK_END in t else ""
                out.append((t, len(self.tok.encode(think, add_special_tokens=False)) if think else 0, False, ""))
        return out

    def _generate(self, rendered, mode, limit):
        torch = self.torch
        if self.kind == "vllm":
            from vllm import SamplingParams
            sp = (SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=limit, seed=self.seed) if mode == "think"
                  else SamplingParams(temperature=0.0, max_tokens=limit))
            res = self.llm.generate(rendered, sp, use_tqdm=False)
            return [r.outputs[0].text for r in res], [len(r.outputs[0].token_ids) for r in res]
        enc = self.tok(rendered, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        enc.pop("token_type_ids", None)
        torch.manual_seed(self.seed)
        kw = (dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=20) if mode == "think" else dict(do_sample=False))
        with torch.no_grad():
            gen = self.model.generate(**enc, max_new_tokens=limit, pad_token_id=self.tok.pad_token_id, **kw)
        new = gen[:, enc["input_ids"].shape[1]:]
        texts = [self.tok.decode(g, skip_special_tokens=False).replace(self.tok.pad_token or "", "") for g in new]
        texts = [re.sub(r"<\|im_end\|>.*", "", t, flags=re.S).replace("<|endoftext|>", "") for t in texts]
        return texts, [int((g != self.tok.pad_token_id).sum()) for g in new]

    def _forced(self, text):
        """Scores of the six letters as the next token, after the thinking is closed for the model."""
        torch = self.torch
        if self.kind == "vllm":
            from vllm import SamplingParams
            res = self.llm.generate([text], SamplingParams(temperature=0.0, max_tokens=1, logprobs=20), use_tqdm=False)
            top = res[0].outputs[0].logprobs[0]                    # {token id: Logprob}
            return [max((top[j].logprob for j in js if j in top), default=-1e9) for js in self.letter_ids]
        if self.model is None:
            from transformers import AutoModelForCausalLM
            self.model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=torch.bfloat16, device_map="auto").eval()
        enc = self.tok([text], return_tensors="pt", add_special_tokens=False).to(self.model.device)
        with torch.no_grad():
            lp = torch.log_softmax(self.model(**enc).logits[0, -1, :].float(), dim=-1)
        return [max(lp[j].item() for j in js) for js in self.letter_ids]


if __name__ == "__main__":
    main()
