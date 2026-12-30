"""Rewrite the last table of TRAINING_LOG.md from the stored scores. Needs no torch, so it can run where nothing is trained.

  python -m src.train.table
"""

import json
from pathlib import Path

STORE = Path("runs/progress")  # Clips and numbers. Not in Git.
LOG, MARK = Path("TRAINING_LOG.md"), "<!-- Written by src.train.record. Do not edit below. -->"


def table():
    rows = {(r["run"], r["iteration"]): r for r in map(json.loads, open(STORE / "checkpoints.jsonl"))}  # A rescored policy replaces its old row.
    out = ["| Run | Iteration | Rule | Landed | Never fell | Tail strikes | Clearance | Shake | Clip |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows.values():
        n, shake = r["attempts"], "fell" if r["shake_rad_s"] is None else f"{r['shake_rad_s']:.2f}"
        out.append(f"| {r['run']} | {r['iteration']} | {r.get('rule', 1)} | {r['landed']}/{n} | {r['still_up']}/{n} | {r['strikes']}/{n} | {r['clearance_cm']} cm | {shake} | {'`' + r['clip'] + '`' if r['clip'] else 'not filmed'} |")
    text = LOG.read_text()
    LOG.write_text(text[:text.index(MARK)] + MARK + "\n\n" + "\n".join(out) + "\n")


if __name__ == "__main__":
    table()
