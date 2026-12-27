# Damage-to-material chain: code, checkpoints and results

Code and data for the paper "[AI-Driven Framework for Estimating Debris and Recoverable Construction Materials from Post-Disaster Building Damage]" (anonymised for review). The repository holds an open chain that
turns building damage probabilities from pre/post-disaster satellite images into debris mass and
recoverable construction material (concrete, brick, steel, timber, other), with Monte Carlo
uncertainty, and applies it to a part of Rafah, Gaza.

## 1. Layout
| Folder | Content |
|---|---|
| `code/chain/` | `chain_core.py` (damage -> debris -> Monte Carlo -> sensitivity; named `task1_v2.py` in the original working folder), `chain_run.py` (stages 1 to 3), `chain_ablation.py`, `run_rafah_all.ps1`, `collect_rafah.py`, calibration scripts, `check_scale.py` |
| `code/damage_model/` | fork of the xView2 first-place solution (its `LICENSE` is kept) with the training/evaluation scripts used here |
| `code/material/` | CODD cleaning, YOLO and Mask R-CNN scripts |
| `code/qa/` | question-answering evaluation scripts |
| `checkpoints/` | damage models (seeds 42, 123, 2026), material detectors (YOLOv8l-seg, YOLO11l-seg, YOLOv9c-seg, three seeds each), interface model; `checkpoints_sha256.csv` gives a SHA-256 hash of each file |
| `results/` | per-run outputs behind the tables (see section 5) |
| `rafah_metadata/` | `rafah_tiles.csv`, `study_area.csv` |

## 2. Environment
Python [version], CUDA [version], packages in `requirements.txt` (`pip install -r requirements.txt`).
Hardware used: [GPU/CPU] (also written to `hardware_table.csv` in each run folder).

## 3. Third-party data (not included)
| Resource | Used for | Source |
|---|---|---|
| xBD | training and calibration of the damage model | Gupta et al. (2019), arXiv:1911.09296 [dataset link] |
| CODD (Mendeley Data) | training and evaluation of the material detectors | [citation and licence copied from the dataset page] |
| Google Earth Pro screenshots | Rafah case study | Google LLC, Google Earth Pro 7.3.6; imagery of May 2022 and May 2024. Third-party imagery, **not redistributed** |
| UNOSAT/UNEP debris quantification | external reference | UNOSAT & UNEP (2024), published July 2024, damage assessment of 6 July 2024 |
The ground-level photographs used in the material test are third-party and not included.

## 4. Settings of the reported Rafah runs
- Imagery: 15 screenshots (5 rows x 3 columns), each cut into a left and a right half, giving 30 tile pairs of 1024 x 1024 pixels; pixel size 0.3833 m (measured, two measurements within 1.6%; `check_scale.py`). The tiles are not georeferenced. See `rafah_metadata/`.
- Damage models: `res34_ordinal_cutmix_sampler_FIXED_seed{42,123,2026}.pth`.
- Temperatures (fitted on xBD): seed 42 = 2.200, seed 123 = 2.260, seed 2026 = 1.7145. Each seed was also run with T = 1 (`_noT` folders).
- Working scale `--target-gsd 0.93`, `--gf-mode source`, `--gsd-uncertainty 0.033`, 1,000 Monte Carlo runs, Monte Carlo seed 42.
- Material detector for stage 3: `yolov8l_aug_seed123` (`best.pt`), confidence 0.25.
- Run folders are named `seed<seed>_T` (own temperature) and `seed<seed>_noT` (T = 1); each contains `chain_config.json` with the full arguments.

## 5. Where each result is
| Paper item | File |
|---|---|
| Calibration (temperature, ECE, reliability diagrams) | `results/calibration/*/calibration.json`, `reliability*.png` |
| Expected buildings per damage class | `results/rafah/rafah_damage_classes.csv` |
| Debris, recovered material, landfill (all runs) | `results/rafah/rafah_summary.csv`, `rafah_over_seeds.csv` |
| Material table | `results/rafah/rafah_by_material.csv` |
| Comparison with the external estimate | `results/rafah/seed*_*/comparison_with_reference.csv` |
| One-at-a-time sensitivity | `results/rafah/rafah_sensitivity.csv` |
| Chain ablation | `results/rafah/rafah_ablation.csv` |
| Ground-photo test (Appendix A) | `results/rafah/seed*_*/stage3_ground_photo_areas.csv` |
| Material detector evaluation | `results/material_detection_validation`|
| Question-answering evaluation | `qa/results` |

## 6. Reproducing the Rafah runs
1. Place the tile pairs (`row<r>_col<c>_pre_partL.png`, `..._post_...`) in a folder; they are not included.
2. Edit the settings block at the top of `code/chain/run_rafah_all.ps1` (paths to tiles, photos, detector, weights).
3. `powershell -ExecutionPolicy Bypass -File .\run_rafah_all.ps1`; then `python collect_rafah.py` and
   `python chain_ablation.py --root .\RAFAH --ref-area-km2 65 --covered-km2 <area>`.

## 7. Limitations of the released material
The estimates are assumption-dependent and not field-validated (see the paper). The Rafah imagery cannot be redistributed. Results can differ slightly between GPUs and library versions.

## 8. Licence
Code: [MIT or Apache-2.0]. The damage-model folder keeps the xView2 solution's licence. Checkpoints inherit the terms of their base models (YOLO: check the Ultralytics licence; interface model: [base model and licence]).

## 9. Citation
[Anonymised until acceptance.]


