# Explainable Deep Learning for Diabetic Retinopathy Detection

Capstone Project 2 (CP2) code of Tan Yong Wei (24003717), Bachelor of Computer Science, Sunway University. Supervisor: Dr Claymond Lim.

The project grades diabetic retinopathy (DR) from colour fundus photographs on the five-grade international scale (0 No DR to 4 Proliferative DR) and explains each grade through image regions. A photograph is cropped, padded to a square and resized to 384 × 384 pixels. It is then divided into about 256 superpixels with boundary-aware SLIC. DenseNet121 features are averaged inside each superpixel, a graph attention network (GAT) exchanges information between neighbouring regions, and a Transformer combines the regions into one grade. The explanations show the regions the model drew on (Attention Rollout) and the links between neighbouring regions that most affect the grade score. Retina Insight is a local web prototype that shows the grade and both explanations.

This is research code. It is not a medical device and its output is not a diagnosis.

## Model variants

| Variant | Superpixels | Graph attention |
|---|---|---|
| A0 | standard SLIC | no |
| A1 | boundary-aware SLIC | no |
| A2 | standard SLIC | yes |
| A3 | boundary-aware SLIC | yes |

A3 at epoch 21 is the main model. It is used for the explanations and in Retina Insight.

## Repository layout

| Path | Contents |
|---|---|
| `*_v1.py` in this folder | The v1 pipeline: data split and preprocessing, model stages, training, test evaluation, explanations and the IDRiD external evaluation (run order below) |
| `experiments/` | Two supplementary studies on the A3 model (`aptos_fov_v1`, `aptos_fov_study`), each with its own README |
| `v2/` | Additional training runs on the Sunway Advanced Computing Facility (SACF): learning-rate schedule pilot, Exp 1 (A0–A3 under the v2 protocol), Exp 2a (with synthetic images), Exp 3 (oversampling control), their test and IDRiD evaluation and explanations. See `v2/README.md` |
| `v2/synthesis/` | Synthetic image generation with Stable Diffusion 1.5 and LoRA, the image filters and the shortcut check. See `v2/synthesis/README.md` |
| `retina_ui_v2/` | Retina Insight, the local Gradio app, with its upload check. See `retina_ui_v2/README.md` and `retina_ui_v2/VALIDATION.md` |
| `experiments/browser_timing/` | Script that times Retina Insight in a browser (see its README) |

## Not in this repository

| Item | Where it comes from | Where it goes |
|---|---|---|
| APTOS 2019 labels (`train.csv`) and images (`train_images/`) | Kaggle, APTOS 2019 Blindness Detection | project root |
| IDRiD grading and segmentation packages | Porwal et al. (2018), IEEE DataPort, doi:10.21227/H25W98, CC BY 4.0 | `IDRiD/raw/` |
| Processed 384 × 384 images | made by `preprocess_dataset_v1.py` | `processed_images_384_v1/` |
| Audit tables, splits, run folders, checkpoints, evaluation and explanation results, the upload-check build | made by the scripts | `environment/` |

The split starts from the APTOS audit tables in `environment/data_audit/` (`eligible_images_v1.csv`, `data_decisions_v1.csv`, `near_duplicate_constraints_v1.csv`). These tables, the trained checkpoints and all results are kept with the project files and are not published here.

## Setup (Windows, Git Bash, Python 3.12.1, NVIDIA GPU with CUDA 12.6)

```bash
cd /c/CP2
python -m venv .venv
source .venv/Scripts/activate
pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r v2/requirements_v2.txt
python retina_ui_v2/setup_ui.py
```

`v2/requirements_v2.txt` holds the versions of the laptop environment used for v1 (PyTorch Geometric 2.8.0.post1, NumPy 2.5.2, Pillow 12.3.0, Matplotlib 3.11.2). `setup_ui.py` adds Gradio 6.31.0 for the app without changing the other packages. The synthesis stage uses its own environment (`v2/synthesis/requirements_sd.txt`).

## v1 run order

Run each script from the project root. Most stages check the files of the stage before them and write their results under `environment/data_audit/`. A script's first lines show its options, and most long stages accept `--resume`.

1. Data: `create_split_v1.py` (grouped, stratified 70/15/15 split of the 3,504 audited images), `preview_preprocessing_v1.py`, `preprocess_dataset_v1.py`, then `dataset_v1.py` (input pipeline check).
2. Model stages, in order: `boundary_map_v1.py`, `superpixels_v1.py`, `regional_features_v1.py`, `region_adjacency_v1.py`, `gat_v1.py`, `token_preparation_v1.py`, `vit_encoder_v1.py`, `classifier_v1.py`.
3. Training and test: `train_v1.py` (a short check by default), `train_v1.py --mode train --variant A0` and likewise for A1, A2 and A3, then `evaluate_v1.py --mode test`.
4. Explanations: `attention_rollout_v1.py`, `gat_relations_v1.py`, `faithfulness_v1.py` (five fixed training images), then `xai_test_v1.py` (all 524 test images).
5. IDRiD external evaluation: `idrid_audit_v1.py`, `idrid_cohort_v1.py`, `idrid_overlap_v1.py` (screens for images shared with APTOS, reads `train.csv`), `idrid_overlap_review_v1.py`, `idrid_final_cohort_v1.py`, `idrid_preprocess_v1.py`, `idrid_evaluate_v1.py`, `idrid_xai_v1.py`, `idrid_boundary_quality_v1.py`.

The v2 code imports these files unchanged. The tag `v1-final` marks the v1 code.

## Retina Insight

```bash
python retina_ui_v2/gate_build.py
python retina_ui_v2/app.py --check
python retina_ui_v2/app.py
```

The first command builds the upload check once (about an hour on the laptop GPU). The app then opens at `http://127.0.0.1:7860` and serves this computer only. Details are in `retina_ui_v2/README.md`.

## Credits and licences

- APTOS 2019 Blindness Detection data: Asia Pacific Tele-Ophthalmology Society, through Kaggle. Not redistributed here.
- IDRiD: Porwal, P., Pachade, S., Kamble, R., Kokare, M., Deshmukh, G., Sahasrabuddhe, V., & Meriaudeau, F. (2018). Indian Diabetic Retinopathy Image Dataset (IDRiD): A database for diabetic retinopathy screening research. *Data, 3*(3), 25. https://doi.org/10.3390/data3030025. Licensed under CC BY 4.0. Images shown by the project are cropped and resized.
- `v2/synthesis/third_party/train_dreambooth_lora.py`: Hugging Face diffusers example script, Apache License 2.0 (see the `LICENSE-diffusers.txt` and `NOTICE.md` beside it).
- Stable Diffusion 1.5 weights are not included. `v2/synthesis/download_sd15.py` downloads them from their model page.
