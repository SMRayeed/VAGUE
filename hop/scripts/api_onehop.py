#!/usr/bin/env python3
"""The single-hop questions (make_onehop.py) for closed models, through api_run.py: the same prompts, Batch API, answer
format and cost check, with one job that asks every question with the bridge's passage (p1) and with no passage (closed).

    python3 api_onehop.py test   --items eval4/onehop/items_onehop.jsonl --models claude-opus-5-5 claude-haiku-5-5 --out eval4/api_onehop_test
    python3 api_onehop.py submit --items eval4/onehop/items_onehop.jsonl --models ... --out eval4/api_onehop --test-answers eval4/api_onehop_test --cap 25
    python3 api_onehop.py status --out eval4/api_onehop
    python3 api_onehop.py fetch  --items eval4/onehop/items_onehop.jsonl --out eval4/api_onehop

Every option of api_run.py works here. The open-ended and high-effort jobs are always off. Answers go to
<out>/answers/<model>@low.jsonl, in the format hop_report.py reads with --onehop.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import api_run as A  # noqa: E402

A.JOBS["core"] = {"main": ["closed", "p1"], "hop1": []}


def plan_counts(items, reason_n):
    main = sum(not A.is_hop1(i) for i in items)
    return {("core", "closed"): main, ("core", "p1"): main, ("reason", "p12"): 0}


A.plan_counts = plan_counts

if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] in ("test", "cost", "submit"):
        args += ["--no-open", "--high"]                  # an empty --high: no reasoning job
    if "--test-hop1" not in args:
        args += ["--test-hop1", "0"]
    sys.argv = [sys.argv[0]] + args
    A.main()
