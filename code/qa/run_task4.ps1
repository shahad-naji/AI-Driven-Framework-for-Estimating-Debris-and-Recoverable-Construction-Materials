# run_task4.ps1 - Task 4 end to end, 5 material-grouped folds.
# Run from the project folder (the one that contains .\pipeline and .\Datasets).
#   .\run_task4.ps1
# Optional second Arabic encoder (check the exact name on Hugging Face first):
#   .\run_task4.ps1 -OtherModel "<hub id>" -OtherTag other
# Optional zero-shot QA model for the baseline (the MARBERTv2 TyDiQA checkpoint you used):
#   .\run_task4.ps1 -ZeroShotModel "<hub id or folder>" -ZeroShotTag marbert
# Not tested on Windows by me: if a line fails, run the python command on its own.
param(
    [string]$Data = ".\Datasets\qa_dataset_ar.json",
    [string]$Base = "asafaya/bert-base-arabic",
    [string]$OtherModel = "",
    [string]$OtherTag = "other",
    [string]$ZeroShotModel = "",
    [string]$ZeroShotTag = "marbert",
    [int]$Folds = 5,
    [int]$SplitSeed = 1,
    [int]$SeedBase = 100
)
$ErrorActionPreference = "Stop"
$P = ".\pipeline"


python "$P\qa_split_export.py" --data $Data --out-dir TASK4_folds --folds $Folds --seed $SplitSeed
if ($LASTEXITCODE -ne 0) { throw "qa_split_export.py failed with exit code $LASTEXITCODE" }

for ($i = 0; $i -lt $Folds; $i++) {
    $tr = "TASK4_folds\fold${i}_train.json"
    $te = "TASK4_folds\fold${i}_test.json"
    $seed = $SeedBase + $i

    # 1. overlap audit for this fold -> clean subset
    python "$P\qa_leakage_audit.py" --train $tr --test $te --q-col question --a-col answer --out-dir "TASK4_audit\fold$i"
    if ($LASTEXITCODE -ne 0) { throw "qa_leakage_audit.py failed for fold $i with exit code $LASTEXITCODE" }
    $clean = "TASK4_audit\fold$i\test_clean.csv"

    # 2. systems: fine-tuned main model (+ optional second encoder)
    $systems = @(@{tag = "main"; model = $Base})
    if ($OtherModel -ne "") { $systems += @{tag = $OtherTag; model = $OtherModel} }
    foreach ($s in $systems) {
        $out = "TASK4_models\$($s.tag)_fold$i"
        python "$P\qa_train_fold.py" --train $tr --out-dir $out --seed $seed --base-model $s.model
        if ($LASTEXITCODE -ne 0) { throw "qa_train_fold.py failed for $($s.tag) fold $i with exit code $LASTEXITCODE" }
        python "$P\qa_eval.py" --model $out --test $te --train $tr --out-dir "TASK4_eval\$($s.tag)_full_fold$i"
        if ($LASTEXITCODE -ne 0) { throw "qa_eval.py (full) failed for $($s.tag) fold $i with exit code $LASTEXITCODE" }
        python "$P\qa_eval.py" --model $out --test $clean --train $tr --out-dir "TASK4_eval\$($s.tag)_clean_fold$i"
        if ($LASTEXITCODE -ne 0) { throw "qa_eval.py (clean) failed for $($s.tag) fold $i with exit code $LASTEXITCODE" }
    }

    # 3. optional zero-shot baseline (no training)
    if ($ZeroShotModel -ne "") {
        python "$P\qa_eval.py" --model $ZeroShotModel --test $te --train $tr --out-dir "TASK4_eval\${ZeroShotTag}_full_fold$i"
        if ($LASTEXITCODE -ne 0) { throw "qa_eval.py (zero-shot full) failed for fold $i with exit code $LASTEXITCODE" }
        python "$P\qa_eval.py" --model $ZeroShotModel --test $clean --train $tr --out-dir "TASK4_eval\${ZeroShotTag}_clean_fold$i"
        if ($LASTEXITCODE -ne 0) { throw "qa_eval.py (zero-shot clean) failed for fold $i with exit code $LASTEXITCODE" }
    }
}

python "$P\qa_aggregate.py" --eval-dir TASK4_eval --reference main --out-dir TASK4_summary
if ($LASTEXITCODE -ne 0) { throw "qa_aggregate.py failed with exit code $LASTEXITCODE" }

