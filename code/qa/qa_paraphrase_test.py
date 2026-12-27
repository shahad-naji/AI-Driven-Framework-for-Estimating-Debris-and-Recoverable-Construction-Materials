#!/usr/bin/env python3
"""
qa_paraphrase_test.py - Task 4: do the models answer reworded questions?

Takes each fold's TEST file (SQuAD-style, same template as your dataset) and writes
copies in which every question is replaced by a differently worded question of the
same type. Contexts and answers (text and answer_start) are NOT changed, so no new
facts are introduced. Score the models you ALREADY trained on these files: no retraining.

If EM stays near the original value, the models read the question. If it falls, the
original score came from memorised question templates (report that as a result).

  python qa_paraphrase_test.py --folds-dir TASK4_folds --out-dir TASK4_para --n-folds 5
  python qa_paraphrase_test.py --self-test

Questions whose type is not in PARAPHRASES are left out and listed (add them below,
e.g. the yes/no recyclability question). The wordings below were written by Claude:
have a native Arabic speaker (you or your professor) confirm each one is natural and
asks for the same thing. Edit freely; keep the keys exactly as printed in per_type.csv.
"""
import argparse, json, os, re, sys

_DIAC = re.compile(r"[ً-ٰٟـ]")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def norm_ar(s):  # same normalisation as qa_eval.py
    s = _DIAC.sub("", str(s))
    s = re.sub("[أإآٱ]", "ا", s).replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"\s+", " ", _PUNCT.sub(" ", s.lower())).strip()


# key = normalised original question (as in per_type.csv); value = rewordings
PARAPHRASES = {
    "كم كميه ثاني اكسيد الكربون الموفره لكل طن": [
        "ما مقدار ثاني أكسيد الكربون الذي يتم توفيره عن كل طن؟",
        "كم يوفّر الطن الواحد من انبعاثات ثاني أكسيد الكربون؟"],
    "كم نسبه ناتج التدوير": [
        "ما النسبة التي تنتج عن عملية التدوير؟",
        "كم تبلغ نسبة المادة الناتجة بعد التدوير؟"],
    "ما استخدام الماده في اعاده البناء": [
        "كيف تُستخدم المادة عند إعادة البناء؟",
        "في أي استخدام تدخل المادة أثناء إعادة الإعمار؟"],
    "ما استهلاك الطاقه": [
        "كم تبلغ الطاقة المستهلكة؟",
        "ما مستوى الطاقة التي تحتاجها العملية؟"],
    "ما المعدات المستخدمه في اعاده التدوير": [
        "ما الآلات اللازمة لإعادة التدوير؟",
        "أي معدات تحتاجها عملية التدوير؟"],
    "ما تكلفه اعاده التدوير": [
        "كم تبلغ كلفة إعادة التدوير؟",
        "ما مستوى تكلفة عملية التدوير؟"],
    "ما طريقه اعاده الاستخدام": [
        "كيف يمكن إعادة استخدام المادة؟",
        "بأي طريقة تُعاد المادة للاستخدام؟"],
    "ما طريقه اعاده التدوير": [
        "كيف تتم إعادة تدوير المادة؟",
        "ما أسلوب تدوير المادة؟"],
}


def paraphrase_file(src, dst, variant, table=PARAPHRASES):
    d = json.load(open(src, encoding="utf-8"))
    kept, dropped = 0, {}
    for item in d["data"]:
        for p in item["paragraphs"]:
            new = []
            for qa in p["qas"]:
                key = norm_ar(qa["question"])
                opts = table.get(key)
                if not opts:
                    dropped[key] = dropped.get(key, 0) + 1
                    continue
                qa = dict(qa, question=opts[variant % len(opts)], id="%s_p%d" % (qa.get("id"), variant))
                new.append(qa); kept += 1
            p["qas"] = new
        item["paragraphs"] = [p for p in item["paragraphs"] if p["qas"]]
    json.dump(d, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return kept, dropped


def self_test():
    import tempfile
    t = {"data": [{"title": "x", "paragraphs": [{"context": "المادة أ. التكلفة متوسط.", "qas": [
        {"id": "1", "question": "ما تكلفة إعادة التدوير؟", "answers": [{"text": "متوسط", "answer_start": 16}]},
        {"id": "2", "question": "هل المادة قابلة؟", "answers": [{"text": "نعم", "answer_start": 0}]}]}]}]}
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "a.json"), os.path.join(td, "b.json")
        json.dump(t, open(a, "w", encoding="utf-8"), ensure_ascii=False)
        kept, dropped = paraphrase_file(a, b, 1)
        o = json.load(open(b, encoding="utf-8"))
        qa = o["data"][0]["paragraphs"][0]["qas"]
        assert kept == 1 and len(qa) == 1 and len(dropped) == 1
        assert qa[0]["question"] != "ما تكلفة إعادة التدوير؟"
        assert qa[0]["answers"] == t["data"][0]["paragraphs"][0]["qas"][0]["answers"]
    print("self-test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--folds-dir", default="TASK4_folds")
    ap.add_argument("--out-dir", default="TASK4_para")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--variants", type=int, default=2)
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    os.makedirs(a.out_dir, exist_ok=True)
    for i in range(a.n_folds):
        src = os.path.join(a.folds_dir, "fold%d_test.json" % i)
        for v in range(a.variants):
            dst = os.path.join(a.out_dir, "fold%d_test_p%d.json" % (i, v))
            kept, dropped = paraphrase_file(src, dst, v)
            print("fold %d variant %d: %d questions kept" % (i, v, kept))
            if v == 0 and dropped:
                print("   NOT paraphrased (add to PARAPHRASES):", dropped)


if __name__ == "__main__":
    main()

