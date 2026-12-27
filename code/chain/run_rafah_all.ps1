# run_rafah_all.ps1 - the full Rafah case study.
#   Step A (once, before everything): scale test on ONE tile pair, at two scales
#       .\pipeline\run_rafah_all.ps1 -ScaleTest "<folder with one pre/post tile pair>"
#   Step B: all runs (3 model seeds x [own temperature, T=1] = 6 runs), then the summary
#       .\pipeline\run_rafah_all.ps1
#       .\pipeline\run_rafah_all.ps1 -Seeds 2026     # only one seed (to check the output first)
# Run from the project folder (the one with xView2_Project and pipeline). A finished run is skipped.
param([int[]]$Seeds = @(), [string]$ScaleTest = "")

# ------------------------------ SETTINGS (fill the <...> ones) ------------------------------
$TILES   = "C:\Users\bolaky\PycharmProjects\Rebuild\xView2_Project\rafah_new"      # *pre*.png and *post*.png
$PHOTOS  = "C:\Users\bolaky\PycharmProjects\Rebuild\rafah _ material"        # third-party ground photos
$YOLO    = "C:\Users\bolaky\PycharmProjects\Rebuild\runs\seg_train_aug4\yolov8l_aug_seed123\weights\best.pt"
$PRE     = "05/2022"
$POST    = "05/2024"
$GSD     = 0.3833    # m/px of the Rafah tiles, measured in Google Earth Pro
$TARGET  = 0.93      # m/px the damage models were trained at (xBD 0.465 m, squeezed 1024 -> 512)
$GSDUNC  = 0.033     # assumed pixel-size band: 2 x the 1.6% spread of two Ruler measurements
$MCSEED  = 42        # Monte Carlo seed (not the model seed), the same for every run
$MCRUNS  = 1000
$TEMPS   = @{ 42 = 2.200; 123 = 2.260; 2026 = 1.7145 }   # model seed -> its own fitted temperature
# --------------------------------------------------------------------------------------------

function W($s) { ".\res34_ordinal_cutmix_sampler_FIXED_seed$s.pth" }

# The log files and run outputs are written under this directory.
New-Item -ItemType Directory -Force -Path ".\RAFAH_1" | Out-Null

if ($ScaleTest -ne "") {
  $s = 2026
  foreach ($t in @($TARGET, 0.465)) {
    $out = ".\RAFAH_1\scaletest_$t"
    Write-Host "=== scale test at $t m/px -> $out (open the *_instances.png files and compare the outlines)"
    python .\pipeline\chain_core.py --gsd $GSD --target-gsd $t --gf-mode source --gsd-uncertainty $GSDUNC `
      --image-folder $ScaleTest --model (W $s) --temperature $TEMPS[$s] --n-mc 50 --save-debug --out-dir $out
  }
  exit 0
}

foreach ($p in @($TILES, $PHOTOS, $YOLO)) { if ($p -like "<*") { Write-Host "Fill in the SETTINGS block first ($p)"; exit 1 } }
if ($Seeds.Count -eq 0) { $Seeds = @($TEMPS.Keys | Sort-Object) }

foreach ($s in $Seeds) {
  if (-not (Test-Path (W $s))) { Write-Host "Weights not found: $(W $s)"; continue }
  foreach ($mode in @("T", "noT")) {
    $temp = if ($mode -eq "T") { $TEMPS[$s] } else { 1.0 }
    $out  = ".\RAFAH_1\seed$s`_$mode"
    if (Test-Path "$out\chain_config.json") { Write-Host "skip (done): $out"; continue }
    Write-Host "=== model seed $s, temperature $temp -> $out"
    python .\pipeline\chain_run.py --gsd $GSD --target-gsd $TARGET --gf-mode source `
      --gsd-uncertainty $GSDUNC --image-folder $TILES --ground-photos $PHOTOS --material-model $YOLO `
      --pre-date $PRE --post-date $POST --model (W $s) --temperature $temp --seed $MCSEED --n-mc $MCRUNS `
      --out-dir $out 2>&1 | Tee-Object -FilePath "$out`_log.txt"
  }
}
python .\pipeline\collect_rafah.py --root .\RAFAH_1

