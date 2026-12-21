#!/usr/bin/env python3
"""Lets router.Scorer (used by recover.py) load a 70B model: bfloat16 and several GPUs.

Two small edits, each applied once (a copy of the file before the edit is kept as <file>.orig):
  router.py   Scorer reads PAGE_DTYPE (default float32, as before) and spreads the model over all GPUs
              when the job has more than one (device_map="auto"). With one GPU or the CPU nothing changes.
  recover.py  the shared-prompt self-check tolerance reads PAGE_SELFCHECK_TOL (default 1e-3, as before).
              In bfloat16 the cached and plain scores differ by rounding, so the job sets 0.05.

    python3 scripts/patch_big.py scripts
"""
import os
import shutil
import sys

ROUTER_OLD = """        try:
            m = AutoModelForCausalLM.from_pretrained(model_name,
                                                     dtype=torch.float32)
        except TypeError:
            m = AutoModelForCausalLM.from_pretrained(model_name,
                                                     torch_dtype=torch.float32)
        self.model = m.to(self.device).eval()"""

ROUTER_NEW = """        dt = getattr(torch, os.environ.get("PAGE_DTYPE", "float32"))
        multi = self.device == "cuda" and torch.cuda.device_count() > 1
        kw = {"device_map": "auto"} if multi else {}
        try:
            m = AutoModelForCausalLM.from_pretrained(model_name, dtype=dt, **kw)
        except TypeError:
            m = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dt, **kw)
        self.model = (m if multi else m.to(self.device)).eval()"""

RECOVER_OLD = "self.ok = diff < 1e-3"
RECOVER_NEW = 'self.ok = diff < float(os.environ.get("PAGE_SELFCHECK_TOL", "1e-3"))'


def edit(path, old, new, marker):
    text = open(path, encoding="utf-8").read()
    if marker in text:
        print(f"already patched: {path}")
        return
    if text.count(old) != 1:
        sys.exit(f"cannot patch {path}: the expected code was found {text.count(old)} times (expected once). "
                 f"Nothing was changed. Upload this file and it will be patched by hand.")
    if not os.path.exists(path + ".orig"):
        shutil.copy2(path, path + ".orig")
    open(path, "w", encoding="utf-8").write(text.replace(old, new))
    print(f"patched: {path} (original kept as {path}.orig)")


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "scripts"
    router, recover = os.path.join(d, "router.py"), os.path.join(d, "recover.py")
    txt = open(router, encoding="utf-8").read()
    if "\nimport os" not in txt and "PAGE_DTYPE" not in txt:
        sys.exit(f"{router} does not import os; nothing was changed")
    edit(router, ROUTER_OLD, ROUTER_NEW, "PAGE_DTYPE")
    txt = open(recover, encoding="utf-8").read()
    if "\nimport os" not in txt and "PAGE_SELFCHECK_TOL" not in txt:
        sys.exit(f"{recover} does not import os; nothing was changed")
    edit(recover, RECOVER_OLD, RECOVER_NEW, "PAGE_SELFCHECK_TOL")


if __name__ == "__main__":
    main()
