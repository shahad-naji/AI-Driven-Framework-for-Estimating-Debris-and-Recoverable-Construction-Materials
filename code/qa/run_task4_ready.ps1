# run_task4_ready.ps1 - Task 4, ready to run. Run from the project folder
# (the one that contains .\pipeline and .\Datasets), after copying all qa_*.py,
# check_tokenizers.py and run_task4.ps1 into .\pipeline.
#   .\pipeline\run_task4_ready.ps1
# Models (Hugging Face ids, checked to exist; tokenizer compatibility is checked by the first step):
#   main      asafaya/bert-base-arabic                      (your base model)
#   camelbert CAMeL-Lab/bert-base-arabic-camelbert-msa      (second Arabic encoder, fine-tuned the same way)
#   marbert   MostafaAhmed98/MARBERTv2-finetuned-ar-tydiqa  (zero-shot baseline; confirm it is the checkpoint you used)
$ErrorActionPreference = "Stop"
$P = ".\pipeline"
$Data = ".\Datasets\qa_dataset_ar.json"
$Base = "asafaya/bert-base-arabic"
$Other = "CAMeL-Lab/bert-base-arabic-camelbert-msa"
$Zero = "MostafaAhmed98/MARBERTv2-finetuned-ar-tydiqa"

python "$P\qa_split_export.py" --data $Data --out-dir TASK4_folds --folds 5 --seed 1
python "$P\check_tokenizers.py" --train TASK4_folds\fold0_train.json --models $Base $Other $Zero
if ($LASTEXITCODE -ne 0) { Write-Host "Tokenizer check failed: fix or drop that model before training."; exit 1 }

& "$P\run_task4.ps1" -Data $Data -Base $Base -OtherModel $Other -OtherTag camelbert -ZeroShotModel $Zero -ZeroShotTag marbert
Copy-Item -Recurse -Force TASK4_models\main_fold0\run_config.json TASK4_summary\run_config_main_fold0.json

