#!/usr/bin/env python3
"""
qa_leakage_audit.py  -  Task 4: leakage audit of the Arabic QA set.

Measures, between a TRAIN file and a TEST file:
  1. exact-string overlap of ANSWERS (after Arabic normalisation)
  2. containment overlap of answers (one normalised answer inside the other)
  3. near-duplicate overlap of QUESTIONS (character n-gram TF-IDF cosine,
     the maximum over all training questions, reported as a distribution)
Then writes a leakage-controlled test set: every test row whose answer appears
verbatim in training is removed (add --drop-near-dups to also remove near-duplicate
questions). If your questions are templates ("ما طريقة إعادة التدوير؟" for every
material) the question text is identical by construction: the table reports that,
and the leak to worry about is the answer string and the shared context template.

    python qa_leakage_audit.py --train train.csv --test test.csv \
        --q-col question --a-col answer --out-dir TASK4 --sim-threshold 0.80

Input: .csv, .json (list of dicts), .jsonl, or SQuAD-style .json.
Nothing here decides the threshold for you: choose --sim-threshold BEFORE you
look at the scores, write it down, and keep it. Removing rows is only a check.
If the clean set becomes tiny or whole answer categories vanish, the real fix
is to WRITE NEW test items (new contexts, new answer wording), not to filter.
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd

_DIAC = re.compile(r"[ً-ٰٟـ]")  # harakat, dagger alef, tatweel
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def norm_ar(s):
    s = "" if s is None else str(s)
    s = s.translate(_DIGITS)
    s = _DIAC.sub("", s)
    s = re.sub("[أإآٱ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه")
    s = _PUNCT.sub(" ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def load(path, q_col, a_col):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext == ".jsonl":
        df = pd.read_json(path, lines=True)
    else:
        d = json.load(open(path, encoding="utf-8"))
        if isinstance(d, dict) and "data" in d:  # SQuAD style
            rows = []
            for art in d["data"]:
                for p in art.get("paragraphs", []):
                    for qa in p.get("qas", []):
                        ans = qa.get("answers") or []
                        rows.append({q_col: qa["question"],
                                     a_col: ans[0]["text"] if ans else "",
                                     "context": p.get("context", "")})
            df = pd.DataFrame(rows)
        else:
            df = pd.DataFrame(d)
    if q_col not in df or a_col not in df:
        raise SystemExit("Columns %r / %r not found. Columns present: %s"
                         % (q_col, a_col, list(df.columns)))
    return df.reset_index(drop=True)


def max_similarity(test_q, train_q):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
    vec.fit(list(train_q) + list(test_q))
    A, B = vec.transform(test_q), vec.transform(train_q)
    sims = (A @ B.T).toarray()
    return sims.max(1), sims.argmax(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--q-col", default="question")
    ap.add_argument("--a-col", default="answer")
    ap.add_argument("--out-dir", default="TASK4")
    ap.add_argument("--sim-threshold", type=float, default=0.80)
    ap.add_argument("--drop-near-dups", action="store_true",
                    help="ALSO remove rows whose question (+context) similarity reaches the "
                         "threshold. Off by default: templated questions are identical across "
                         "materials, so this usually removes everything")
    ap.add_argument("--min-clean", type=int, default=30,
                    help="warn when the clean test set has fewer rows than this")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    tr, te = load(a.train, a.q_col, a.a_col), load(a.test, a.q_col, a.a_col)
    tr_a = tr[a.a_col].map(norm_ar)
    te_a = te[a.a_col].map(norm_ar)
    tr_q = tr[a.q_col].map(norm_ar)
    te_q = te[a.q_col].map(norm_ar)

    train_answers = set(tr_a)
    exact = te_a.isin(train_answers)
    contain = np.array([
        any((x and (x in y or y in x)) for y in train_answers) if not e else True
        for x, e in zip(te_a, exact)])
    msim, nearest = max_similarity(te_q.tolist(), tr_q.tolist())
    near = msim >= a.sim_threshold
    same_q = te_q.isin(set(tr_q))
    pair_sim = None
    if "context" in tr and "context" in te:
        trp = (tr_q + " " + tr["context"].map(norm_ar)).tolist()
        tep = (te_q + " " + te["context"].map(norm_ar)).tolist()
        pair_sim, _ = max_similarity(tep, trp)

    n = len(te)
    rows = [
        ("test rows", n),
        ("train rows", len(tr)),
        ("distinct normalised test answers", te_a.nunique()),
        ("distinct normalised train answers", tr_a.nunique()),
        ("answers verbatim in training (%)", 100 * exact.mean()),
        ("answers contained in / containing a training answer (%)", 100 * contain.mean()),
        ("questions with max similarity >= %.2f (%%)" % a.sim_threshold, 100 * near.mean()),
        ("questions with max similarity >= 0.95 (%)", 100 * (msim >= .95).mean()),
        ("question text identical to a training question (%)", 100 * same_q.mean()),
        ("question max-similarity: median", float(np.median(msim))),
        ("question max-similarity: p10", float(np.percentile(msim, 10))),
        ("question max-similarity: p90", float(np.percentile(msim, 90))),
    ]
    if pair_sim is not None:
        rows += [("question+context max-similarity: median", float(np.median(pair_sim))),
                 ("question+context max-similarity: p10", float(np.percentile(pair_sim, 10))),
                 ("question+context max-similarity: p90", float(np.percentile(pair_sim, 90))),
                 ("question+context similarity >= %.2f (%%)" % a.sim_threshold,
                  100 * (pair_sim >= a.sim_threshold).mean())]
    tab = pd.DataFrame(rows, columns=["statistic", "value"])
    tab.to_csv(os.path.join(a.out_dir, "overlap_table.csv"), index=False)

    pd.DataFrame({"test_row": range(n), "max_sim": msim, "nearest_train_row": nearest,
                  "answer_verbatim_in_train": exact, "answer_contained": contain}
                 ).to_csv(os.path.join(a.out_dir, "per_row_overlap.csv"), index=False)

    drop = exact.values | (near if a.drop_near_dups else False)
    clean = te[~drop]
    clean.to_csv(os.path.join(a.out_dir, "test_clean.csv"), index=False, encoding="utf-8-sig")
    te[drop].to_csv(os.path.join(a.out_dir, "test_removed.csv"), index=False, encoding="utf-8-sig")

    print(tab.to_string(index=False, float_format=lambda v: "%.3f" % v))
    print("\nremoved %d of %d test rows; clean set has %d rows (%d distinct answers)"
          % (drop.sum(), n, len(clean), te_a[~drop].nunique()))
    chk = norm_ar
    still = clean[a.a_col].map(chk).isin(train_answers).sum()
    print("verbatim answer overlap left in clean set: %d (must be 0)" % still)
    if len(clean) < a.min_clean:
        print("WARNING: fewer than %d clean rows. Filtering is not enough: write new "
              "test items whose answers do not occur in training." % a.min_clean)
    if len(clean) == 0:
        print("The whole test set leaks. That is a finding; report it.")
    print("Outputs in", a.out_dir)


if __name__ == "__main__":
    main()

