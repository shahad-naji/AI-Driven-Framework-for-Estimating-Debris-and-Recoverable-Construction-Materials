#!/usr/bin/env python3
"""
qa_eval.py  -  Task 4: score any QA system on a test file, with honest baselines.

Reports exact match (EM) and token-level F1 after Arabic normalisation, overall
and per QUESTION TYPE (the normalised question text, i.e. one row per field such
as recycling method, cost, energy, yield). Also reports a no-model baseline: for
each question type, always answer with the most frequent TRAINING answer. If your
model barely beats that on closed-vocabulary fields ("نعم", "منخفض", numbers),
the score reflects the answer vocabulary, not understanding.

  # a fine-tuned or zero-shot extractive model (HF directory or hub id)
  python qa_eval.py --model ../Ara-QA --test TASK4_splits/mat_test.json \
      --train TASK4_splits/mat_train.json --out-dir TASK4_eval_main

  # any other system: a CSV with a `prediction` column, one row per test question
  python qa_eval.py --pred-csv preds.csv --test mat_test.json --train mat_train.json

The model path uses a proper span search (end >= start, context tokens only,
length <= --max-answer-tokens), not the independent argmax of the example in
the training script. It is untested here without PyTorch: run
`python qa_eval.py --self-test` first (checks metrics and span logic offline).
"""
import argparse
import collections
import json
import os
import re

import numpy as np
import pandas as pd

_DIAC = re.compile(r"[ً-ٰٟـ]")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def norm_ar(s):
    s = "" if s is None else str(s)
    s = _DIAC.sub("", s.translate(_DIGITS))
    s = re.sub("[أإآٱ]", "ا", s).replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"\s+", " ", _PUNCT.sub(" ", s.lower())).strip()


def f1_tokens(pred, gold):
    p, g = norm_ar(pred).split(), norm_ar(gold).split()
    if not p or not g:
        return float(p == g)
    common = collections.Counter(p) & collections.Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    pr, rc = n / len(p), n / len(g)
    return 2 * pr * rc / (pr + rc)


def em(pred, gold):
    return float(norm_ar(pred) == norm_ar(gold))


def load_squad(path):
    if path.lower().endswith(".csv"):  # e.g. test_clean.csv written by qa_leakage_audit.py
        df = pd.read_csv(path)
        return df[["context", "question", "answer"]].reset_index(drop=True)
    d = json.load(open(path, encoding="utf-8"))
    rows = []
    for item in d["data"]:
        for p in item["paragraphs"]:
            for qa in p["qas"]:
                ans = qa["answers"][0]["text"] if qa.get("answers") else ""
                rows.append({"context": p["context"], "question": qa["question"], "answer": ans})
    return pd.DataFrame(rows)


def best_span(start_logits, end_logits, offsets, seq_ids, max_len=30):
    """Best (start, end) token pair inside the context (sequence id 1)."""
    ctx = [i for i, s in enumerate(seq_ids) if s == 1]
    best, arg = -1e30, (None, None)
    for i in ctx:
        for j in ctx:
            if j < i or j - i + 1 > max_len:
                continue
            sc = start_logits[i] + end_logits[j]
            if sc > best:
                best, arg = sc, (i, j)
    if arg[0] is None:
        return None
    return arg[0], arg[1], offsets[arg[0]][0], offsets[arg[1]][1]


def predict_model(model_name, df, max_len, max_ans):
    os.environ["USE_TF"] = "0"
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(
        model_name, use_safetensors=True).eval()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    out = []
    for q, c in zip(df["question"], df["context"]):
        enc = tok(q, c, truncation="only_second", max_length=max_len,
                  return_offsets_mapping=True, return_tensors="pt")
        offs = enc.pop("offset_mapping")[0].tolist()
        seq = enc.sequence_ids(0)
        with torch.no_grad():
            o = model(**{k: v.to(dev) for k, v in enc.items()})
        sp = best_span(o.start_logits[0].cpu().numpy(), o.end_logits[0].cpu().numpy(), offs, seq, max_ans)
        out.append("" if sp is None else c[sp[2]:sp[3]])
    return out


def majority_baseline(train, test):
    train = train.assign(t=train["question"].map(norm_ar))
    maj = {t: collections.Counter(g["answer"].map(norm_ar)).most_common(1)[0][0]
           for t, g in train.groupby("t")}
    glob = collections.Counter(train["answer"].map(norm_ar)).most_common(1)[0][0]
    return [maj.get(norm_ar(q), glob) for q in test["question"]]


def summarise(df, preds, name):
    d = df.assign(pred=preds)
    d["em"] = [em(p, g) for p, g in zip(d["pred"], d["answer"])]
    d["f1"] = [f1_tokens(p, g) for p, g in zip(d["pred"], d["answer"])]
    d["type"] = d["question"].map(norm_ar)
    return d, {"system": name, "n": int(len(d)), "EM": float(100 * d["em"].mean()),
               "F1": float(100 * d["f1"].mean())}


def self_test():
    assert em("نَعَم", "نعم") == 1.0
    assert f1_tokens("سحقها إلى ركام", "سحقها الى ركام") > 0.6
    assert norm_ar("٨٥٪") == "85"
    # token 0 = question (seq 0) with the highest logits; tokens 2-4 = context (seq 1)
    sl = np.array([9, 0, 5, 1, 9, 0.])
    el = np.array([9, 0, 1, 6, 2, 0.])
    offs = [(0, 1), (1, 2), (2, 5), (6, 9), (10, 14), (0, 0)]
    seq = [0, 0, 1, 1, 1, None]
    i, j, cs, ce = best_span(sl, el, offs, seq)
    assert (i, j) == (2, 3) and (cs, ce) == (2, 9), (i, j, cs, ce)  # not token 0, and end >= start
    sl2 = np.array([0, 0, 0, 9.]); el2 = np.array([0, 0, 9, 0.])
    assert best_span(sl2, el2, [(0, 0)] * 4, [0, 0, 1, 1], 30)[0] <= best_span(sl2, el2, [(0, 0)] * 4, [0, 0, 1, 1], 30)[1]
    print("self-test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--pred-csv")
    ap.add_argument("--test")
    ap.add_argument("--train")
    ap.add_argument("--out-dir", default="TASK4_eval")
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--max-answer-tokens", type=int, default=30)
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.test or not (a.model or a.pred_csv):
        raise SystemExit("need --test and one of --model / --pred-csv")
    os.makedirs(a.out_dir, exist_ok=True)
    test = load_squad(a.test)
    preds = (pd.read_csv(a.pred_csv)["prediction"].fillna("").tolist() if a.pred_csv
             else predict_model(a.model, test, a.max_len, a.max_answer_tokens))
    if len(preds) != len(test):
        raise SystemExit("prediction count %d != test rows %d" % (len(preds), len(test)))
    d, s = summarise(test, preds, a.model or a.pred_csv)
    results = [s]
    types = d.groupby("type")[["em", "f1"]].mean().mul(100).add_prefix("model_")
    if a.train:
        mp = majority_baseline(load_squad(a.train), test)
        d2, s2 = summarise(test, mp, "majority answer per question type (no model)")
        results.append(s2)
        types = types.join(d2.groupby("type")[["em", "f1"]].mean().mul(100).add_prefix("majority_"))
    types["n"] = d.groupby("type").size()
    d.to_csv(os.path.join(a.out_dir, "predictions.csv"), index=False, encoding="utf-8-sig")
    types.round(1).to_csv(os.path.join(a.out_dir, "per_type.csv"), encoding="utf-8-sig")
    json.dump(results, open(os.path.join(a.out_dir, "metrics.json"), "w"), indent=2)
    print(pd.DataFrame(results).round(2).to_string(index=False))
    print("\nper question type (model vs majority):")
    print(types.round(1).to_string())


if __name__ == "__main__":
    main()

