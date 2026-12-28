# Damage-to-material chain: code, checkpoints and results

Code and data for the paper **"AI-Driven Framework for Estimating Debris and Recoverable Construction Materials from Post-Disaster Building Damage"** (anonymised for review). The repository holds an open chain that turns building damage probabilities from pre/post-disaster satellite images into debris mass and recoverable construction material (concrete, brick, steel, timber, other), with Monte Carlo uncertainty, and applies it to a part of Rafah, Gaza.

## 1. Layout

| Folder / File | Content |
|---|---|
| `code/chain/` | Damage-to-debris estimation and Monte Carlo pipeline (`phoenix_chain.py`, `phoenix_pipeline.py`), ablation, Rafah run script, result collection, calibration, and scale-check scripts. |
| `code/material/` | CODD dataset auditing and cleaning, YOLO training, and validation scripts. |
| `code/qa/` | Question-answering training, evaluation, split export, leakage audit, and paraphrase evaluation scripts. |
| `checkpoints/damage_model/` | Three damage-model checkpoints (seeds 42, 123, and 2026), temperature calibration, and run configurations. |
| `checkpoints/material/` | Material detector checkpoints for YOLOv8l-seg, YOLO11l-seg, and YOLOv9c-seg, with three seeds per architecture. |
| `checkpoints/qa_cv_models/` | Question-answering cross-validation model checkpoints and associated configuration/tokenizer files. |
| `checkpoints_sha256.csv` | SHA-256 hashes for checkpoint files. |
| `results/` | Per-run outputs, calibration results, material detector validation, and Rafah case-study results (see Section 5). |
| `qa/` | Question-answering evaluation data and results. |
| `rafah_metadata/` | Rafah tile and study-area metadata. |
| `study_area.csv`, `rafah_tiles.csv` | Study-area and tile metadata files. |

## 2. Environment

The recorded Rafah runs used:

| Component | Version / Configuration |
|---|---|
| Operating system | Windows 11 |
| Python | 3.12.5 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| PyTorch | 2.5.1+cu121 |
| NumPy | 2.4.4 |
| OpenCV | 4.13.0 |
| Ultralytics | 8.3.212 |
| Inference device | CUDA |

Hardware and runtime information is also recorded in `hardware_table.csv` and `runtime_table.csv` within the individual Rafah run folders.

## 3. Third-party data (not included)

| Resource | Used for | Source |
|---|---|---|
| xBD | Training and calibration of the damage model | Gupta et al. (2019), *xBD: A Dataset for Assessing Building Damage from Satellite Imagery*, arXiv:1911.09296. [Dataset link] |
| CODD (Mendeley Data) | Training and evaluation of the material detectors | Demetriou, Demetris; Mavromatidis, Pavlos; Petrou, Michael; Nicolaides, Demetris (2023), "Construction and Demolition Waste Object Detection Dataset (CODD)", Mendeley Data, V2. https://doi.org/10.17632/wds85kt64j.2 |
| Google Earth Pro screenshots | Rafah case study | Google LLC, Google Earth Pro 7.3.6; imagery of May 2022 and May 2024. Third-party imagery, **not redistributed**. |
| UNOSAT/UNEP debris quantification | External reference | UNOSAT & UNEP (2025), *Gaza Strip - Preliminary Debris Quantification*, assessment dated 4 April 2025 and published May 2025. |

The ground-level photographs used in the material test are third-party and are not included in this repository.

## 4. Settings of the reported Rafah runs

- **Imagery:** 15 screenshots (5 rows × 3 columns), each divided into a left and a right half, giving 30 pre/post tile pairs of 1024 × 1024 pixels.
- **Pixel size:** 0.3833 m/px, measured using two scale measurements with a spread of 1.6% (`check_scale.py`).
- **Tile georeferencing:** The recorded run configurations do not specify a georeferenced tile CSV. The repository includes Rafah metadata separately.
- **Damage models:** Three random-seed runs (42, 123, and 2026). The committed checkpoint filenames are `res34_ordinal_cutmix_sampler_seed42.pth`, `res34_ordinal_cutmix_sampler_seed123.pth`, and `res34_ordinal_cutmix_sampler_seed2026.pth`. The recorded run configurations refer to external checkpoint paths with `_FIXED_` in their filenames; exact checkpoint identity has not been established.
- **Temperatures (fitted on xBD):** seed 42 = 2.200, seed 123 = 2.260, seed 2026 = 1.7145. Each seed was also run with T = 1 (`_noT` folders).
- **Working scale:** `--target-gsd 0.93`, `--gf-mode source`, `--gsd-uncertainty 0.033`, 1,000 Monte Carlo runs, Monte Carlo seed 42.
- **Damage probabilities:** Soft damage probabilities.
- **Structure types:** `structure_types=false`; all buildings are treated as reinforced concrete.
- **Material detector for stage 3:** `yolov8l_aug_seed123` (`best.pt`), confidence threshold 0.25. The recorded configuration references an external working-directory path; the repository contains a similarly named checkpoint, but their exact identity has not been established.
- **Ground-photo stage:** 2,000 bootstrap samples. The run records report 50 photographs, 33 with detections, and 118 detections.
- **Building extraction:** 815 detected buildings across the 30 tile pairs, including 148 tile-edge/partial buildings.
- **Reference comparison:** The recorded configuration uses 6,503,788 tonnes as the external debris reference.
- **Run folders:** `seed<seed>_T` (own temperature) and `seed<seed>_noT` (T = 1); each contains `chain_config.json` with the recorded arguments.

## 5. Where each result is

| Paper item | File |
|---|---|
| Calibration (temperature, ECE, reliability diagrams) | `results/calibration/*/calibration.json`, reliability diagrams |
| Expected buildings per damage class | `results/rafah/rafah_damage_classes.csv` |
| Debris, recovered material, landfill (all runs) | `results/rafah/rafah_summary.csv`, `rafah_over_seeds.csv` |
| Material table | `results/rafah/rafah_by_material.csv` |
| Comparison with the external estimate | `results/rafah/seed*_*/comparison_with_reference.csv` |
| One-at-a-time sensitivity | `results/rafah/rafah_sensitivity.csv` |
| Chain ablation | `results/rafah/rafah_ablation.csv` |
| Ground-photo test (Appendix A) | `results/rafah/seed*_*/stage3_ground_photo_areas.csv` |
| Material detector evaluation | `results/material_detection_validation/` |
| Question-answering evaluation | `qa/results/` |

Additional Rafah outputs are stored in the individual run folders, including:

- `stage_by_stage_table.csv`
- `stage3_composition_comparison.csv`
- `stage3_photos_used.csv`
- `stage2_conversion/summary_results.csv`
- `stage2_conversion/material_summary.csv`
- `stage2_conversion/damage_class_summary.csv`
- `stage2_conversion/sensitivity_analysis.csv`

## 6. Reproducing the Rafah runs

The repository contains the scripts, model checkpoints, experiment configurations, and recorded results. However, the current release is not fully self-contained for reproducing the complete Rafah experiments from scratch.

The original run instructions and script require correction before they can be used as a verified one-command reproduction workflow.

In particular:

- `code/chain/run_rafah_all.ps1` references an older `pipeline/` directory and script names that do not match the current repository layout.
- The current chain scripts include dependencies on external code that is not included in the repository.
- Some recorded run configurations refer to external model checkpoint paths.
- The original satellite tile pairs and third-party ground-level photographs are not included.

The recorded outputs and run configurations are provided for inspection. A complete reproduction requires restoring the external inputs and dependencies and aligning the run script with the current repository structure.

## 7. Limitations of the released material

The estimates are assumption-dependent and not field-validated (see the paper). The Rafah imagery cannot be redistributed. Ground-level photographs are third-party data, are not a random sample of the study area, and are not individually linked to the satellite-detected buildings.

Surface-area material proportions are treated as proxies for material mass proportions. Demolition coefficients derived from published literature are transferred to the Rafah context. Tile-edge buildings may be only partially visible. Domain-shift and localization errors are not fully represented in the Monte Carlo uncertainty intervals.

Results can differ slightly between GPUs and library versions.

## 8. Licence

No separate open-source licence is specified for this repository. Third-party datasets, imagery, pretrained models, and software libraries remain subject to their respective terms and licences. Consult their original sources before downloading or reusing them.

## 9. Citation

[Anonymised until acceptance.]

### Dataset references

**xBD**

Gupta, R. et al. (2019). *xBD: A Dataset for Assessing Building Damage from Satellite Imagery*. arXiv:1911.09296.

**CODD**

Demetriou, Demetris; Mavromatidis, Pavlos; Petrou, Michael; Nicolaides, Demetris (2023). "Construction and Demolition Waste Object Detection Dataset (CODD)". Mendeley Data, V2. https://doi.org/10.17632/wds85kt64j.2
