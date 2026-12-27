#!/usr/bin/env python3
"""
qa_split_export.py  -  Task 4 helper: export the splits you need to audit.

Reads the SQuAD-style file used by your training script (data -> paragraphs ->
context + qas -> question + answers) and writes three things:

  orig_train.json / orig_eval.json
      The split your training script made: flattened rows, then
      Dataset.train_test_split(test_size=0.1, seed=42). Needs `datasets`.
      This shows how much the INTERNAL evaluation leaks (the same material row
      and the same template appear on both sides).

  mat_train.json / mat_test.json
      A split by MATERIAL: every context of one material goes to the same side,
      so no test material is ever seen in training. The material is read from
      the context ("المادة <name> ..."). This is the split to train on for the
      leakage-controlled evaluation.

    python qa_split_export.py --data ../Datasets/qa_dataset_ar.json \
        --out-dir TASK4_splits --test-frac 0.2 --seed 1

Output files are SQuAD-style, so qa_leakage_audit.py and qa_eval.py read them.
For a test that uses every material, add --folds 5 (grouped k-fold by material).

A split by material still shares answer strings in closed-vocabulary fields
("نعم", "منخفض", "متوسط", "مرتفع", numbers): run qa_leakage_audit.py on the
result and decide how to handle those fields (see qa_eval.py, per-type report).
"""
import argparse
import json
import os
import re

import numpy as np


def flatten(path):
    d = json.load(open(path, encoding="utf-8"))
    rows = []
    for item in d["data"]:
        for p in item["paragraphs"]:
            for qa in p["qas"]:
                for ans in qa["answers"]:
                    rows.append({"context": p["context"], "question": qa["question"],
                                 "answer_text": ans["text"], "answer_start": ans["answer_start"],
                                 "id": qa.get("id")})
    return rows


def material_of(context):
    m = re.match(r"\s*المادة\s+(\S+)", context)
    return m.group(1) if m else context[:40]


def to_squad(rows):
    by_ctx = {}
    for r in rows:
        by_ctx.setdefault(r["context"], []).append(r)
    paras = []
    for ctx, rs in by_ctx.items():
        paras.append({"context": ctx, "qas": [
            {"id": str(r.get("id") or "%d_%d" % (hash(ctx) % 10**8, i)),
             "question": r["question"],
             "answers": [{"text": r["answer_text"], "answer_start": r["answer_start"]}]}
            for i, r in enumerate(rs)]})
    return {"data": [{"title": "split", "paragraphs": paras}]}


def dump(rows, path):
    json.dump(to_squad(rows), open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote %-24s %4d rows, %3d contexts" % (path, len(rows), len({r["context"] for r in rows})))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", default="TASK4_splits")
    ap.add_argument("--test-frac", type=float, default=0.2, help="share of MATERIALS held out")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--folds", type=int, default=0,
                    help="K > 1: write K material-grouped folds (fold<i>_train.json / "
                         "fold<i>_test.json). Every material is tested exactly once, so all "
                         "of the data is used for testing, one training run per fold.")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rows = flatten(a.data)
    print("flattened rows:", len(rows))

    try:  # the split your training script made
        from datasets import Dataset
        ds = Dataset.from_dict({k: [r[k] for r in rows] for k in rows[0]})
        sp = ds.train_test_split(test_size=0.1, seed=42)
        tr = [dict(zip(sp["train"].column_names, v)) for v in zip(*[sp["train"][c] for c in sp["train"].column_names])]
        ev = [dict(zip(sp["test"].column_names, v)) for v in zip(*[sp["test"][c] for c in sp["test"].column_names])]
        dump(tr, os.path.join(a.out_dir, "orig_train.json"))
        dump(ev, os.path.join(a.out_dir, "orig_eval.json"))
        print("  original split: %d eval contexts also occur in train: %d"
              % (len({r["context"] for r in ev}),
                 len({r["context"] for r in ev} & {r["context"] for r in tr})))
    except ImportError:
        print("`datasets` not installed: skipped the original split (pip install datasets).")

    mats = sorted({material_of(r["context"]) for r in rows})
    rng = np.random.default_rng(a.seed)
    if a.folds > 1:
        order = list(rng.permutation(mats))
        groups = [set(order[i::a.folds]) for i in range(a.folds)]
        for i, g in enumerate(groups):
            print("fold %d held-out materials: %s" % (i, sorted(map(str, g))))
            dump([r for r in rows if material_of(r["context"]) not in g],
                 os.path.join(a.out_dir, "fold%d_train.json" % i))
            dump([r for r in rows if material_of(r["context"]) in g],
                 os.path.join(a.out_dir, "fold%d_test.json" % i))
        return
    k = max(1, int(round(a.test_frac * len(mats))))
    test_m = set(rng.choice(mats, k, replace=False))
    print("materials: %d, held out: %d -> %s" % (len(mats), k, sorted(test_m)))
    dump([r for r in rows if material_of(r["context"]) not in test_m], os.path.join(a.out_dir, "mat_train.json"))
    dump([r for r in rows if material_of(r["context"]) in test_m], os.path.join(a.out_dir, "mat_test.json"))


if __name__ == "__main__":
    main()

