# run_task4_paraphrase.ps1 - score the ALREADY TRAINED fold models on reworded questions (no retraining).
# Run from the project folder after run_task4_ready.ps1 finished (needs TASK4_folds and TASK4_models).
#   .\pipeline\run_task4_paraphrase.ps1
$ErrorActionPreference = "Stop"
$P = ".\pipeline"
python "$P\qa_paraphrase_test.py" --folds-dir TASK4_folds --out-dir TASK4_para --n-folds 5 --variants 2
foreach ($tag in @("main", "camelbert")) {
  for ($i = 0; $i -lt 5; $i++) {
    for ($v = 0; $v -lt 2; $v++) {
      python "$P\qa_eval.py" --model "TASK4_models\${tag}_fold$i" --test "TASK4_para\fold${i}_test_p$v.json" --train "TASK4_folds\fold${i}_train.json" --out-dir "TASK4_eval_para\${tag}_p${v}_fold$i"
    }
  }
}
# Compare EM of TASK4_eval_para\*\metrics.json (first row = model) with TASK4_eval\*_full_fold*\metrics.json.
 

