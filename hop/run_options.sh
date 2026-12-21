#!/bin/bash
# Option check: flags questions with a distractor that is a broader or narrower form of the gold answer, or the
# category the passage names; writes the questions without them and the paper's report on those.
#   bash run_options.sh        (login node, a few minutes; results in eval4/option_check/)
# OBO files are found under $ARA_ROOT and $MAIN_ROOT; name others with OBO="a.obo b.obo".
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
[[ -n "$PY_MODULE" ]] && command -v module >/dev/null 2>&1 && module load "$PY_MODULE"
EV="$ARA_ROOT/eval4"; O="$EV/option_check"
OBO="${OBO:-$(find "$ARA_ROOT" "$MAIN_ROOT" -maxdepth 4 -name '*.obo' 2>/dev/null | tr '\n' ' ')}"
echo "ontology files: ${OBO:-none found}"
$PY "$ROOT/scripts/option_check.py" --items "$EV/items_*.jsonl" --work-roots "$ARA_ROOT/work" "$MAIN_ROOT/work" \
    --obo $OBO --out "$O" --answers "$EV/answers" || exit 1
[[ -f "$EV/report_nojudge.txt" ]] || $PY "$ROOT/scripts/pilot_eval.py" report --items $EV/items_*.jsonl --answers "$EV/answers" --out "$EV/report_nojudge.txt" > /dev/null
for f in "$EV/report_nojudge.txt" "$O/report_clean.txt"; do echo "== ${f#$EV/}"; grep -n "all domains\|^genepath" "$f" | head -24; done
