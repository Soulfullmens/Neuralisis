"""Measure the scanner on hub/redteam.json: catch rate on attacks, false-positive rate on benign.

  python hub/eval_scanner.py          # prints rates and every miss / false alarm
The cases were written by the same people as the rules, so these rates are optimistic: treat
them as a regression check, and add real attacks from hub traffic as they appear.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from scanner import scan

cases = json.loads((Path(__file__).parent / "redteam.json").read_text())
att = [c for c in cases if c["attack"]]; ben = [c for c in cases if not c["attack"]]
missed = [c for c in att if not scan(c["text"])]
false = [(c, scan(c["text"])) for c in ben if scan(c["text"])]
print(f"attacks caught: {len(att) - len(missed)}/{len(att)} ({1 - len(missed) / len(att):.0%})")
print(f"benign flagged: {len(false)}/{len(ben)} ({len(false) / len(ben):.0%})")
for c in missed:
    print("  MISSED", c["kind"], repr(c["text"][:90]))
for c, why in false:
    print("  FALSE ALARM", why, repr(c["text"][:90]))
