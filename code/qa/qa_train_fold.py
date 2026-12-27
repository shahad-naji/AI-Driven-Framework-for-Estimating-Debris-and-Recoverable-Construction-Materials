#!/usr/bin/env python3
"""
qa_train_fold.py  -  your Arabic QA training script, made reproducible for Task 4.

Same model, preprocessing and hyper-parameters as your original script
(learning rate 3e-5, batch 4, 4 epochs, weight decay 0.01, max length 384), with
these changes only:
  * trains on ALL rows of --train (no internal 90/10 split; the held-out data is
    the fold's test file, scored later by qa_eval.py)
  * --seed sets the seed for weights, data order and dropout (seed + data_seed)
  * --base-model lets you train a second Arabic encoder for the comparison
  * writes run_config.json (settings, library versions, data hash, counts) at the
    moment of the run, as the plan requires
  * prints how many answers could not be located in the tokenised context
    (those rows would silently train toward the [CLS] token)
  * no checkpoints are kept, only the final model

    python qa_train_fold.py --train TASK4_folds/fold0_train.json \
        --out-dir TASK4_models/main_fold0 --seed 100 \
        --base-model asafaya/bert-base-arabic
"""
import argparse
import hashlib
import json
import os
import platform
import time


def flatten_squad(path):
    d = json.load(open(path, encoding="utf-8"))
    out = []
    for item in d["data"]:
        for p in item["paragraphs"]:
            for qa in p["qas"]:
                for ans in qa["answers"]:
                    out.append({"context": p["context"], "question": qa["question"],
                                "answer_text": ans["text"], "answer_start": ans["answer_start"]})
    return out


def build_features(examples, tokenizer, max_len=384):
    """Tokenise (question, context) and locate the answer span in tokens.
    Returns the features plus the number of answers that could not be located."""
    tok = tokenizer(examples["question"], examples["context"], truncation="only_second",
                    padding="max_length", max_length=max_len, return_offsets_mapping=True)
    starts, ends, missing = [], [], 0
    for i in range(len(examples["context"])):
        offsets = tok["offset_mapping"][i]
        seq = tok.sequence_ids(i)
        s_char = examples["answer_start"][i]
        e_char = s_char + len(examples["answer_text"][i])
        ctx_idx = [k for k, s in enumerate(seq) if s == 1]
        s_pos = e_pos = 0
        if ctx_idx:
            for k in ctx_idx:
                if offsets[k][0] <= s_char < offsets[k][1]:
                    s_pos = k
                if offsets[k][0] < e_char <= offsets[k][1]:
                    e_pos = k
                    break
        if s_pos == 0 or e_pos == 0 or e_pos < s_pos:
            s_pos = e_pos = 0
            missing += 1
        starts.append(s_pos)
        ends.append(e_pos)
    tok["start_positions"], tok["end_positions"] = starts, ends
    tok.pop("offset_mapping")
    return tok, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="SQuAD-style json, e.g. TASK4_folds/fold0_train.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--base-model", default="asafaya/bert-base-arabic")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=384)
    a = ap.parse_args()

    os.environ["USE_TF"] = "0"
    import torch
    import transformers
    from datasets import Dataset
    from transformers import (AutoModelForQuestionAnswering, AutoTokenizer, Trainer,
                              TrainingArguments, set_seed)

    set_seed(a.seed)
    rows = flatten_squad(a.train)
    print("training rows:", len(rows))
    tokenizer = AutoTokenizer.from_pretrained(a.base_model)
    model = AutoModelForQuestionAnswering.from_pretrained(
        a.base_model, use_safetensors=True)

    missing_total = [0]

    def prep(ex):
        tok, miss = build_features(ex, tokenizer, a.max_len)
        missing_total[0] += miss
        return tok

    ds = Dataset.from_dict({k: [r[k] for r in rows] for k in rows[0]})
    ds = ds.map(prep, batched=True, remove_columns=ds.column_names)
    print("answers not located in the tokenised context: %d of %d" % (missing_total[0], len(rows)))

    args = TrainingArguments(
        output_dir=os.path.join(a.out_dir, "_trainer"), learning_rate=a.lr,
        per_device_train_batch_size=a.batch, num_train_epochs=a.epochs,
        weight_decay=a.weight_decay, logging_steps=20, fp16=torch.cuda.is_available(),
        seed=a.seed, data_seed=a.seed, save_strategy="no", report_to="none")
    kw = dict(model=model, args=args, train_dataset=ds)
    try:
        trainer = Trainer(**kw, processing_class=tokenizer)
    except TypeError:
        trainer = Trainer(**kw, tokenizer=tokenizer)

    t0 = time.time()
    trainer.train()
    os.makedirs(a.out_dir, exist_ok=True)
    trainer.save_model(a.out_dir)
    tokenizer.save_pretrained(a.out_dir)
    cfg = {"args": vars(a), "train_rows": len(rows), "answers_not_located": missing_total[0],
           "train_file_sha256": hashlib.sha256(open(a.train, "rb").read()).hexdigest(),
           "seconds": round(time.time() - t0, 1), "date": time.strftime("%Y-%m-%d %H:%M:%S"),
           "torch": torch.__version__, "transformers": transformers.__version__,
           "cuda": torch.cuda.is_available(), "python": platform.python_version()}
    json.dump(cfg, open(os.path.join(a.out_dir, "run_config.json"), "w"), indent=2)
    print("saved", a.out_dir)


if __name__ == "__main__":
    main()

