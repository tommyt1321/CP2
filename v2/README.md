# v2 — additional training runs (CP2)

v2 retrains the v1 model (A0–A3) under the protocol agreed for CP2: early stopping on
validation loss and up to 100 epochs. A pilot on A3 compared the two learning-rate schedules first;
the schedule and its settings were fixed on 8 Dec 2026 (step 3).
The v1 files in the project root are imported unchanged; v1 results stay the CP2 main results.
On 9 Dec 2026 the boundary weight γ of A1/A3 was raised from 2 to 50 (see the table below).
On 10 Dec 2026 worker processes took over the per-image CPU work (augmentation, boundary map,
superpixels) so the GPU waits less; the model inputs and results are unchanged (see the table below).
On 11 Dec 2026 `--synthetic-manifest` was added for Exp 2 (synthetic training images, step 5); without it the
training is unchanged.
On 16 Dec 2026 `evaluate_v2.py` was added: the v2 models on the APTOS test split and on IDRiD (step 6).

## Files

| File | Purpose |
|---|---|
| `train_v2.py` | Training with the v2 rules. `--mode smoke` (default) checks everything on training images only (16 for the worker check, 4 for the updates); `--mode train` runs one variant; `--synthetic-manifest` adds synthetic training images (Exp 2). |
| `compare_v2.py` | Paired bootstrap of two runs on their saved validation predictions; `--pilot` applies the schedule decision rule. |
| `requirements_v2.txt` | Library versions (same as the laptop v1 environment) and install commands. |
| `time_v2.py` | Estimates the epoch time on the current machine (a few real updates; nothing saved except a small JSON). |
| `hpc/setup_data.sbatch` | SACF CPU job: unpacks the uploaded data archive and checks every image against the manifest. |
| `hpc/gpu_check.sbatch` | SACF GPU job: node and GPU info, the v2 smoke for both schedulers, then `time_v2.py`. |
| `hpc/smoke.sbatch` | SACF GPU job (gpu-4c-l4-1g, 30 min): one smoke for one scheduler, optionally with a synthetic manifest (Exp 2). |
| `hpc/train.sbatch` | SACF GPU job (gpu-4c-l4-1g, 24 h): one formal training run; an optional third argument continues a run from its `last.pt` or, for Exp 2, names the synthetic manifest (`.csv`). |
| `status_v2.py` | Lists the v2 runs: epochs saved, last validation loss and QWK, early-stopping counter, finished or not, and the command that continues an unfinished run (for an Exp 3 run, with `hpc/oversample.sbatch`). |
| `evaluate_v2.py` | Step 6: the five v2 models (Exp 1 A0–A3, Exp 2a A3) on the APTOS test split and the IDRiD cohorts, after a validation reproduction check; `--check-only` checks the inputs without reading images. |
| `hpc/evaluate.sbatch` | SACF GPU job (gpu-4c-l4-1g, 3 h limit): unpacks the IDRiD archive if one is named, then runs `evaluate_v2.py`. |
| `xai_v2.py` | Step 7: the v1 explanation pipeline (Attention Rollout, GAT relations, faithfulness, test XAI, IDRiD localisation, boundary quality) for the two A3 models; `--check-only` checks the inputs. |
| `hpc/xai.sbatch` | SACF GPU job (24 h limit): stages 1–5 of `xai_v2.py` for one model; the same command continues a stopped run. |
| `hpc/xai_boundary.sbatch` | SACF CPU job (cpu-8c-cmp, 2 h limit): unpacks the IDRiD segmentation archive if one is named, then runs stage 6 of `xai_v2.py`. |
| `oversample_v2.py` | Step 8: Exp 3, the oversampling control for Exp 2a: A3 trained with one copy of every real training image of grades 1, 3 and 4 (550 rows) instead of the 550 synthetic images; imports `train_v2.py` unchanged. |
| `hpc/oversample.sbatch` | SACF GPU job (gpu-4c-l4-1g or gpu-8c-l4-1g, 24 h limit): `smoke`, `train`, or `train <run>/last.pt` for Exp 3. |
| `evaluate_exp3_v2.py` | Step 8b: Exp3_A3 on validation (reproduction), APTOS test and IDRiD; Exp1_A3 and Exp2a_A3 taken from the accepted step-6 evaluation (hash-checked, not run again); paired bootstraps and the 4 Dec 2026 rule. |
| `hpc/evaluate_exp3.sbatch` | SACF GPU job (gpu-4c-l4-1g or gpu-8c-l4-1g, 1.5 h limit) for `evaluate_exp3_v2.py`. |

## What changes from v1

| | v1 (`train_v1.py`) | v2 (`train_v2.py`) |
|---|---|---|
| Maximum epochs | 30 | 100 |
| Early stopping | validation QWK, patience 7, min_delta 1e-4 | validation weighted loss, patience 15, min_delta 0 |
| Kept checkpoint | highest validation QWK (macro-F1 tie-break) | unchanged |
| LR schedule | cosine, T_max 30 | `--scheduler cosine` (T_max 100) or `--scheduler plateau` (ReduceLROnPlateau on validation loss, factor 0.1, patience 10, min LR 1e-7) — used for all runs since 8 Dec |
| Validation file per epoch | ids, labels, predictions | + logits and softmax probabilities |
| Output folder | `environment/data_audit/training_v1/` | `environment/data_audit/training_v2/` |
| Boundary weight γ of boundary-aware SLIC (A1, A3) | 2 | 50 (decided 9 Dec 2026); plain SLIC (A0, A2) stays 0 |
| Image preparation (augmentation, boundary map, superpixels) | one image after another in the training process | worker processes prepare the coming images while the GPU trains (`--map-workers`, default CPUs − 1, at most 8; `0` = as in v1). Same inputs bit for bit: augmentation is seeded by (seed, epoch, image id), and the smoke compares worker output with the serial output |

Unchanged: split, preprocessing, augmentation, model (apart from γ above), AdamW (1e-5 backbone, 1e-4 new layers,
weight decay 1e-4), batch 2 × accumulation 2, gradient clipping 1.0, float32, class weights, seed 42.

Why worker processes: on SACF the GPU was about 3% busy (job 9249) because each image's superpixels take
about 0.5–0.8 s on the CPU while the GPU step for a batch of 2 takes a few tens of milliseconds, and the
training process used only about 3 of the node's 8 CPUs. The batch size stays 2 × 2 for comparability
with v1, so the GPU will still be far from fully used; the gain is a shorter epoch on the same node.

## Step 1 — smoke check (laptop now, and again on the HPC)

Run from the project root (`C:\CP2`) with the project venv:

```
python v2/train_v2.py --scheduler plateau
python v2/train_v2.py --scheduler cosine
```

Each takes a few minutes and must end with `V2 SMOKE CHECK: PASS`. It checks the schedule and
early-stopping arithmetic against references, checks that every superpixel map uses the v2 boundary
weight (A1/A3 50, A0/A2 0), checks that the worker processes give the same CNN tensors and superpixel
maps as the serial path bit for bit (16 training images, both superpixel methods, with and without
augmentation), then makes two real updates per variant on the four accepted training images with a
checkpoint round trip. It reads no validation or test images. A formal run with worker processes
needs a smoke that ran with worker processes.
Formal training refuses to start unless a smoke PASS exists for exactly the same settings,
scheduler, code, data, library versions and device type, so run the smoke again on the HPC.

## Step 2 — pilot on the HPC (two runs that differ only in the schedule)

```
python v2/train_v2.py --mode train --variant A3 --scheduler cosine
python v2/train_v2.py --mode train --variant A3 --scheduler plateau
```

The two can run at the same time on two GPUs. To continue after a time limit or interruption:

```
python v2/train_v2.py --mode train --variant A3 --scheduler plateau --resume environment/data_audit/training_v2/<run>/last.pt
```

Laptop pace for v1 A3 was about 50 minutes per epoch; the HPC pace is known after the first epoch.

## Step 3 — decision (validation only)

```
python v2/compare_v2.py --a environment/data_audit/training_v2/<cosine run> --b environment/data_audit/training_v2/<plateau run> --pilot
```

Rule fixed before the pilot: ReduceLROnPlateau is used for the remaining runs only if the 95%
interval of QWK(plateau) − QWK(cosine) lies above 0; otherwise cosine is kept. The winning run is
reused as the v2 A3 run. Report both runs either way.

Outcome (8 Dec 2026): no clear difference (QWK plateau − cosine +0.011, 95% CI [−0.009, +0.033]), so
the rule kept cosine; the choice was then revised to ReduceLROnPlateau because cosine needs the
training length in advance, which early stopping does not give. The settings were also changed:
early-stopping patience 15 (in v1 the best validation QWK came 6–11 epochs after the validation-loss
minimum; replaying the v1 logs, patience 15 kept every best checkpoint and patience 10 lost A0's),
scheduler factor 0.1 and patience 10 (PyTorch defaults; the reduction then comes after the 11th
non-improving epoch, as a cooldown before the stop) and min LR 1e-7 (a floor). The pilot runs used
factor 0.5, patience 4 and early-stopping patience 10, so A3 is trained again with the final settings.

## Step 4 — remaining runs

A0, A1, A2 and A3 (again) with ReduceLROnPlateau (Exp 1, real training images only).

## Step 5 — Exp 2: synthetic training images (added 11 Dec 2026)

The synthetic images are listed in a CSV manifest inside `environment/synthesis_v2/` with at least these columns
(other columns, such as the prompt or seed, are kept but not used):

| Column | Value |
|---|---|
| `id_code` | `syn_` followed by lower-case letters, digits or `_` (cannot collide with the 12-character APTOS IDs); unique |
| `diagnosis` | grade 0–4 |
| `split`, `source` | `train`, `synthetic` (synthetic images are never used for validation or test) |
| `output_path` | the PNG, relative to the project root and inside `environment/synthesis_v2/`; RGB 384 × 384 |
| `output_sha256` | SHA-256 of that PNG |

What changes with a manifest:

- The synthetic rows are added after the real training rows; they get the same augmentation, boundary map and
  superpixels as real training images, and each file is checked against its hash on every read.
- The training loss uses class weights N / (5 · count) from the real + synthetic training rows
  (`classifier_v1.training_class_weights`, unchanged), so the added images are not counted twice.
- The validation loss that drives early stopping and the plateau schedule keeps the real-only weights of Exp 1:
  with weights that change with the training set, the same model would get a different monitored loss in Exp 1
  and Exp 2, and the stopping decisions could not be compared.
- The manifest (path, hash, counts per grade, image hashes) and both weight vectors are stored in
  `training_config_v2.json` and in the fingerprint, so an Exp 2 run needs a smoke with the same manifest.
  The smoke also checks the synthetic images in the training path: labels and order, hashes, augmentation active,
  worker output equal to the serial output bit for bit, and the weight arithmetic.
- A run is continued with its `last.pt` only; the manifest stored in the run is used again, and naming another
  manifest is refused.

The manifest is refused if a row breaks any rule above, if two rows share a file, or if a synthetic image is the
same file as a real processed image. On the HPC (the manifest path is an example):

```bash
sbatch ~/CP2/v2/hpc/smoke.sbatch plateau environment/synthesis_v2/<folder>/manifest.csv
sbatch --job-name=a3-exp2 ~/CP2/v2/hpc/train.sbatch A3 plateau environment/synthesis_v2/<folder>/manifest.csv
```

## Step 6 — APTOS test and IDRiD (added 16 Dec 2026)

`evaluate_v2.py` evaluates the validation-selected checkpoint (highest validation QWK, macro-F1 tie-break) of the five
runs that are written into the script: Exp 1 A0 (epoch 35), A1 (24), A2 (24), A3 (24) and Exp 2a A3 (epoch 8). Nothing is
chosen or tuned here. Each step starts only after the previous one passed:

1. Inputs, without reading any image: each run's records (finished, plateau schedule, settings fingerprint, the APTOS
   split records and v1 model code unchanged since training, the `train_v2.py` version of the run, class weights, the
   Exp 2a manifest), the selection and early-stopping rules replayed from the history, the checkpoint against the hash
   in `last.pt`, its boundary weight and a strict load; the library versions must equal those of training. Then the IDRiD
   cohort and preprocessing records and the 507 processed grading images against their recorded SHA-256.
2. Validation reproduction: each model predicts the 527 validation images again with the validation code of training
   (`train_v2.evaluate`); the logits must equal those saved for the selected epoch (`validation_epoch_XXXX.npz`) within
   10⁻³. If not, the run stops before any test image is read.
3. APTOS test: 524 images, once per model.
4. IDRiD: the 507-image union once per model, scored as the primary cohort (502) and the sensitivity cohort (507).
5. From the saved logits: QWK, accuracy, macro-F1, macro precision and recall, per-grade precision/recall/F1, the mean
   recall of grades 1, 3 and 4, one-vs-rest AUC per grade, referable DR (grade ≥ 2: AUC, sensitivity, specificity),
   confusion matrices, the IDRiD official training/testing partitions, and a paired bootstrap of Exp 2a A3 minus
   Exp 1 A3 on each cohort (10,000 resamples over images, seed 42, percentile 95% interval).

IDRiD uses the v1 external evaluation unchanged (`idrid_evaluate_v1.py`: the same processed 384 × 384 images, cohorts,
five precaution exclusions, reading and normalisation), so the v1 and v2 IDRiD results are comparable. The dark side
bands of the v1 IDRiD preprocessing are kept (decided 16 Dec 2026); any band correction would be a separate,
labelled sensitivity analysis. The only change from the v1 loader: the preprocessing records name the laptop folder
`C:\CP2\IDRiD\processed_384_v1`, so the folder is taken relative to the project root and every image is checked by its
hash; the Pillow version is recorded instead of required (PNG decoding is lossless).

Output: `environment/data_audit/evaluation_v2/run_*/` with `evaluation_config_v2.json` (runs, checkpoint hashes, code,
versions, GPU, IDRiD record hashes), `validation_reproduction_v2.csv`, `predictions_v2.csv` (logits and probabilities of
every image and model, validation included), `metrics_v2.csv`, `per_class_v2.csv`, `confusion_v2.csv`,
`idrid_official_partition_metrics_v2.csv`, `bootstrap_v2.csv` and `evaluation_summary_v2.json`; the same folder is packed
into `run_*_results.tar` next to it for download. A stopped run writes `evaluation_status_v2.json`.

## Step 7 — explanations for the two A3 models (added 17 Dec 2026)

`xai_v2.py` runs the explanation pipeline of the v1 A3 model on the two v2 A3 models, Exp 1 A3 (epoch 24) and Exp 2a A3
(epoch 8), with the same images, settings and v1 functions (the v1 files are imported, never edited), so the v1 and v2
explanations can be compared.

| Stage | Images and measures | v1 functions |
|---|---|---|
| 1 Attention Rollout preview | 5 fixed training images (first ID of each grade) | `attention_rollout_v1` |
| 2 GAT relation preview | the same 5 images and superpixel maps | `gat_relations_v1` |
| 3 Faithfulness diagnostic | the same 5 images, 666 interventions each: ranked vs uniform and matched random regions and GAT pairs, budgets 1/5/10/20%, 20 random draws, mean and black fills | `faithfulness_v1` |
| 4 Test XAI | all 524 APTOS test images, rollout + GAT relations + the 666 interventions of each | `xai_test_v1` |
| 5 IDRiD localisation | the 81 IDRiD segmentation images: top 1/5/10/20% rollout regions against the lesion masks (Dice, IoU, component hit, pixel recall; 20 random-region controls) | `idrid_xai_v1` |
| 6 Boundary quality (no model) | the 81 images: boundary recall of SLIC (weight 0) and boundary-aware SLIC (weight 50) against the lesion boundaries | `idrid_boundary_quality_v1` |

What differs from v1, only because the models are the v2 ones:
- the model is the validation-selected v2 checkpoint, checked as in step 6 (run records, selection rule, strict load);
- the superpixels use the boundary weight stored in the checkpoint (50), where the v1 explanation scripts hard-code 2.
  `explain_sample` in `xai_v2.py` is `attention_rollout_v1.explain_sample` with the weight as an argument; with weight
  2 it gives the v1 output. Stage 6 compares weight 0 with 50 (v1 compared 0 with 2); weight 0 is the same
  segmentation in v1 and v2;
- the reference predictions come from the step-6 evaluation (`evaluation_v2/run_20261216_155246_9f5707`): each test
  image's live logits must match within 5 × 10⁻⁴ and give the same grade, as v1 checked against its evaluation cache;
- IDRiD records and images: the folder and Pillow rule of step 6;
- outputs go to `environment/data_audit/xai_v2/` (file names inside come from the v1 functions); figure titles name
  the model where the v1 function takes a name.

Each target continues where it stopped (results are committed per image, in stages 3–4 per intervention) and refuses
to mix results made with other code, data, model or settings. Output: `xai_v2/<model>/<stage>/` with the v1 files and
`stage_config_v2.json`, `stage_state_v2.json`, `stage_summary_v2.json`; `xai_v2/boundary_quality_K256_w50/`; and one
`xai_v2/<target>_results.tar` per target with the summaries, tables, figures and the 5-image previews. The per-image
evidence of stages 4–6 stays on SACF (about 2 GB per model; stage 4 stops before it starts if less than 4.5 GB are
free).

Time (estimate from the v1 laptop runs, not measured on SACF): stage 4 took a median of 44 s per test image (about 7 h
for 524 images); stages 1–3 and 5 together about 10 minutes; stage 6 about 5 minutes on 4 CPU threads.

## Step 8 — Exp 3: oversampling control for Exp 2a (added 17 Dec 2026)

Exp 2a added 550 synthetic images to the training split, one for every real training image of grades 1, 3 and 4
(236 + 124 + 190). A model can gain from that because the images are new or only because grades 1, 3 and 4 appear more
often in each epoch. Exp 3 separates the two: it adds the same 550 rows as a second copy of the real images (random
oversampling of the minority grades), so Exp 2a and Exp 3 differ only in what the extra rows show. The rule fixed on
4 Dec 2026 applies: if the synthetic images do not beat this control, the report claims only "more minority examples".

| | Exp 1 A3 | Exp 2a A3 | Exp 3 A3 |
|---|---|---|---|
| Training rows per epoch | 2,453 real | 2,453 real + 550 synthetic | 2,453 real + 550 copies |
| Rows per grade 0/1/2/3/4 | 1,257 / 236 / 646 / 124 / 190 | 1,257 / 472 / 646 / 248 / 380 | 1,257 / 472 / 646 / 248 / 380 |
| Training-loss class weights | from the real rows | from real + synthetic rows | from real + copied rows (equal to Exp 2a) |
| Validation-loss weights (early stopping, plateau) | real only | real only | real only |

How the copies work (`oversample_v2.py`; `train_v2.py` is imported unchanged):
- each copy has the ID `<id>_copy`, the label of its original and reads the original's PNG, checked against the
  original's SHA-256 on every read. It goes through the training path of the synthetic rows (`TrainingImages`), so it
  gets the same augmentation, boundary map and superpixels as any training image;
- augmentation is seeded by seed, epoch and image ID, so a copy and its original get different random views in the
  same epoch, as two draws of random oversampling would;
- everything else is Exp 1 and Exp 2a: A3, boundary weight 50, plateau schedule, seed 42, up to 100 epochs, early
  stopping on the validation loss (patience 15), checkpoint on the highest validation QWK (macro-F1 breaks ties);
- the record of the copies (count, IDs and hashes, both weight vectors) and the hash of `oversample_v2.py` are part of
  the settings fingerprint, so Exp 3 needs its own smoke, and an Exp 3 run is continued only with `oversample_v2.py`
  (`train_v2.py` refuses it, and `oversample_v2.py` refuses a run without this record).

The smoke runs every `train_v2.py` smoke check, the synthetic-row checks on six copies (labels and order, hash checks,
augmentation active, worker output equal to the serial output bit for bit, class-weight arithmetic), and three checks
on one copy per grade: it reads its original's image, its augmentation differs from its original's in epochs 0 and 1,
and without augmentation it equals its original. Run folders are `environment/data_audit/training_v2/run_*`, as for
every v2 run; `training_config_v2.json` and `training_summary_v2.json` carry `oversampled_training_images`.

Time and cost (projection from the Exp 1 timing, not measured): about 0.28 h per epoch on gpu-4c-l4-1g, as Exp 2a,
so 30–45 epochs take about 8–13 h.

### Step 8b — Exp 3 evaluation (`evaluate_exp3_v2.py`, added 17 Dec 2026)

`evaluate_v2.py` (step 6) accepts only its five models, and Exp1_A3 and Exp2a_A3 need not run again. The new script
imports `evaluate_v2.py` unchanged and evaluates only Exp3_A3:
1. Inputs: the Exp 3 run (finished, A3, plateau, settings equal to Exp 1 A3; the copied rows rebuilt from the project
   records; training class counts and weights equal to Exp 2a's; real-only monitor weights; `train_v2.py` and
   `oversample_v2.py` of the run equal to the recorded versions; selection rule replayed; strict load); the accepted
   step-6 evaluation `run_20261216_155246_9f5707` (summary SHA-256 fixed in the script) with the same code
   (`evaluate_v2.py` and every module it uses), library versions, GPU type, IDRiD images, bootstrap seed and count;
   the files of the Exp1_A3 and Exp2a_A3 runs against the hashes recorded in that evaluation.
2. The accepted evaluation's test/IDRiD measures and its Exp2a_A3 - Exp1_A3 bootstrap, recomputed from its saved
   logits, must be equal before anything new is computed.
3. Exp3_A3: validation reproduction (live logits vs the training npz, within 1e-3), APTOS test (524), IDRiD (507).
4. Measures for the three models on validation, test, IDRiD primary and sensitivity; paired bootstraps (10,000
   resamples, seed 42, the step-6 procedure) for Exp3_A3 - Exp1_A3, Exp2a_A3 - Exp3_A3 and Exp2a_A3 - Exp1_A3; the two
   conditions of the 4 Dec 2026 rule on validation (`rule_check_exp3.csv`). Validation outputs of all three models are
   the training npz of the selected epoch, as in the 12 Dec 2026 comparison.

Output: `environment/data_audit/evaluation_v2/exp3_*/` (config, validation reproduction, metrics, per-class,
confusion, IDRiD official-partition metrics, bootstrap, rule check, Exp3_A3 predictions, summary) and
`exp3_*_results.tar` next to it. About 15–30 min on one L4 (estimate: step 6 took 58 min for five models).

## Boundary weight and later evaluation

Every v2 checkpoint and summary stores `boundary_weight` (A1/A3 50, A0/A2 0), and resuming refuses a
checkpoint made with another weight. The v1 scripts (`evaluate_v1.py`, `xai_test_v1.py`, `idrid_*_v1.py`,
the demo) build A1/A3 superpixels with γ 2: never evaluate or explain a v2 A1/A3 checkpoint with them.
`evaluate_v2.py` (step 6) and `xai_v2.py` (step 7) build the superpixels with the v2 weight and refuse a checkpoint
that stores another one.

## What each run writes (`environment/data_audit/training_v2/run_*`)

`training_config_v2.json` (settings and fingerprints), `training_history_v2.json` (every epoch:
losses, QWK, macro-F1, LR, early-stopping counter, peak GPU memory so far), `validation_epoch_XXXX.npz`,
`best_epoch_XXXX.pt` (highest validation QWK: the checkpoint that is evaluated), `lowest_loss_epoch_XXXX.pt`
(lowest validation loss, kept for later analysis), `last.pt` (for resume), and at the end
`training_summary_v2.json` (including the run's peak GPU memory, allocated and reserved). Each checkpoint is
about 57 MB.

## HPC (SACF)

Portal https://ondemand-sacf.sunway.edu.my (Open OnDemand + Slurm, cluster Lumiere); Slurm account
`fet_student`; undergraduates may run a job for at most 24 hours. Training runs only as batch jobs
(`sbatch`), never on the login node and never inside JupyterLab.

1. Login node (Clusters -> Lumiere Shell Access), once:
   ```bash
   cd ~ && git clone https://github.com/tommyt1321/CP2.git && mkdir -p ~/CP2/environment/hpc_logs
   module load miniconda
   conda create -y -p ~/envs/cp2 -c conda-forge --override-channels python=3.12.1
   ~/envs/cp2/bin/python -m pip install --no-cache-dir torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu126
   ~/envs/cp2/bin/python -m pip install --no-cache-dir torch_geometric==2.8.0.post1 numpy==2.5.2 pillow==12.3.0
   ~/envs/cp2/bin/python -c "import torchvision; torchvision.models.densenet121(weights='IMAGENET1K_V1')"
   ```
   The last line stores the ImageNet DenseNet121 weights in `~/.cache/torch/hub/checkpoints/`,
   which the compute nodes share with the login node.
2. Laptop (Git Bash): pack the data outside the repository and upload `cp2_data_v1.tar` to the
   home folder with Files -> Home Directory -> Upload (one upload may be up to 10 GB):
   ```bash
   mkdir -p /c/CP2_upload
   tar -cf /c/CP2_upload/cp2_data_v1.tar -C /c/CP2 processed_images_384_v1 environment/data_audit/split_v1 environment/data_audit/preprocessing_v1 environment/data_audit/classifier_v1
   ```
   `train_images/`, `IDRiD/` and the v1 checkpoints are not needed for the pilot.
3. Login node: `sbatch ~/CP2/v2/hpc/setup_data.sbatch` -> the log in `~/CP2/environment/hpc_logs/`
   must end with `SETUP PASS`.
4. Login node: `sbatch ~/CP2/v2/hpc/gpu_check.sbatch` (gpu-4c-l4-1g) and
   `sbatch --partition=gpu-2c-l4-1g ~/CP2/v2/hpc/gpu_check.sbatch` -> both logs must show the two smoke
   PASS lines and a `V2 TIMING` block. (Before 8 Dec the cosine smoke printed a harmless PyTorch
   `lr_scheduler.step()` warning from its synthetic schedule test; fixed on 8 Dec.)
5. Pilot (step 2), both runs at the same time on gpu-4c-l4-1g, the partition for every v2 classifier run:
   ```bash
   sbatch --job-name=a3-cosine  ~/CP2/v2/hpc/train.sbatch A3 cosine
   sbatch --job-name=a3-plateau ~/CP2/v2/hpc/train.sbatch A3 plateau
   ~/envs/cp2/bin/python ~/CP2/v2/status_v2.py     # progress; prints the continue command if a run is cut at 24 h
   ```
   Timing on gpu-4c-l4-1g (7 Dec, job 9249): 0.502 h per A3 epoch (laptop 0.763 h, r = 0.66), so 47 full
   epochs fit in one 24-hour job; GPU utilisation about 3% (the per-image superpixel work on the CPU dominates).
6. When both pilot runs have finished, run step 3 as a short CPU job or on the laptop (it reads only the
   saved validation predictions); the login node is not for computation.
7. Exp 1 with the settings of 8 Dec: `cd ~/CP2 && git pull`, then `sbatch ~/CP2/v2/hpc/gpu_check.sbatch`
   (new smoke: the settings and code changed, including γ 50 on 9 Dec) and, once its log shows both
   smoke PASS lines:
   ```bash
   sbatch --job-name=a0-plateau ~/CP2/v2/hpc/train.sbatch A0 plateau
   sbatch --job-name=a1-plateau ~/CP2/v2/hpc/train.sbatch A1 plateau
   sbatch --job-name=a2-plateau ~/CP2/v2/hpc/train.sbatch A2 plateau
   sbatch --job-name=a3-plateau ~/CP2/v2/hpc/train.sbatch A3 plateau
   ```
   These four jobs (submitted 9 Dec, 23:56) were cancelled early on 10 Dec to add the worker processes;
   their unfinished run folders cannot be continued with the new code.
8. Exp 1 again, with worker processes (10 Dec): `cd ~/CP2 && git pull`, move the cancelled run folders out
   of the way so `status_v2.py` does not offer to continue them:
   ```bash
   cd ~/CP2/environment/data_audit/training_v2 && mkdir -p cancelled_20261210 && for r in run_*; do [ -f $r/training_config_v2.json ] && grep -q '"mode": "train"' $r/training_config_v2.json && [ ! -f $r/training_summary_v2.json ] && mv $r cancelled_20261210/; done; ls cancelled_20261210; cd ~
   ```
   then `sbatch ~/CP2/v2/hpc/gpu_check.sbatch`. Its log must show both smoke PASS lines, the line
   `Worker processes: 7 | worker output = serial output, bit for bit: PASS (96 items, 16 TRAIN images)`
   (7 on gpu-4c-l4-1g, which gives the job 8 CPUs), and a `V2 TIMING` block with the new epoch time
   (9 Dec, serial: 0.494 h per A3 epoch). Then submit the four `sbatch` lines of step 7 again.

9. Exp 2 (synthetic training images, step 5): `cd ~/CP2 && git pull` (after any running job that reads
   `train_v2.py` has finished), then `sbatch ~/CP2/v2/hpc/smoke.sbatch plateau <manifest>.csv`; when its log
   ends with `V2 SMOKE CHECK: PASS` and shows the `Synthetic training images` line, submit
   `sbatch --job-name=<variant>-exp2 ~/CP2/v2/hpc/train.sbatch <variant> plateau <manifest>.csv`. The change of
   `train_v2.py` changes the code fingerprint, so Exp 1 smokes no longer match; Exp 1 is finished and is not
   rerun.

10. Step 6 (16 Dec 2026). Laptop (Git Bash): pack the IDRiD grading images and cohort records (about 67 MB, 507 PNG):
   ```bash
   mkdir -p /c/CP2_upload && cd /c/CP2 && tar -cf /c/CP2_upload/idrid_eval_v1.tar IDRiD/processed_384_v1/rgb/grading environment/data_audit/idrid_preprocessing_v1/aligned_384_v1/{idrid_preprocessing_summary_v1.json,preprocessing_state_v1.json,idrid_classification_primary_384_v1.csv,idrid_classification_sensitivity_384_v1.csv,idrid_preprocessing_config_v1.json,idrid_preprocessing_files_v1.json,idrid_preprocessing_review_v1.csv} environment/data_audit/idrid_final_cohort_v1/final_aptos_idrid_v1/{idrid_final_cohort_summary_v1.json,idrid_classification_primary_v1.csv,idrid_classification_sensitivity_v1.csv} && tar -tf /c/CP2_upload/idrid_eval_v1.tar | grep -c png
   ```
   (must print 507), upload `idrid_eval_v1.tar` to the home folder, then on the login node
   `cd ~/CP2 && git pull` and `sbatch ~/CP2/v2/hpc/evaluate.sbatch ~/idrid_eval_v1.tar`. The log must show five
   `VALIDATION REPRODUCTION ... PASS` lines and end with `EVALUATION COMPLETE`; download the `run_*_results.tar` it names.

11. Step 7 (17 Dec 2026). Laptop (Git Bash): pack the IDRiD segmentation images, masks and three records (about 20 MB):
   ```bash
   mkdir -p /c/CP2_upload && cd /c/CP2 && tar -czf /c/CP2_upload/idrid_seg_v1.tar.gz IDRiD/processed_384_v1/rgb/segmentation IDRiD/processed_384_v1/masks/segmentation "IDRiD/raw/A. Segmentation/2. All Segmentation Groundtruths" environment/data_audit/idrid_preprocessing_v1/aligned_384_v1/idrid_segmentation_384_v1.csv environment/data_audit/idrid_preprocessing_v1/aligned_384_v1/idrid_mask_manifest_384_v1.csv environment/data_audit/idrid_final_cohort_v1/final_aptos_idrid_v1/idrid_segmentation_primary_v1.csv && tar -tzf /c/CP2_upload/idrid_seg_v1.tar.gz | grep -c -E '[.](png|tif)$'
   ```
   (must print 807: 81 images, 363 processed masks, 363 original masks). Upload `idrid_seg_v1.tar.gz` to the home folder.
   The figures need matplotlib in `~/envs/cp2` (not used by training; added to `requirements_v2.txt` on 17 Dec 2026).
   Install it on the login node (environment setup is allowed there) without changing any installed package:
   ```bash
   ~/envs/cp2/bin/python -m pip list --format=freeze > ~/cp2_pip_before.txt && ~/envs/cp2/bin/python -m pip install --no-cache-dir "matplotlib==3.11.2" -c ~/cp2_pip_before.txt
   ```
   Each model writes about 2 GB in stage 4, so with both GPU jobs at once `df -h ~` should show at least 6 GB free
   (each job checks only its own 4.5 GB when its stage 4 starts). Then on the login node (one line):
   ```bash
   cd ~/CP2 && git pull && J=$(sbatch --parsable ~/CP2/v2/hpc/xai_boundary.sbatch ~/idrid_seg_v1.tar.gz) && sbatch --dependency=afterany:$J --partition=gpu-4c-l4-1g,gpu-8c-l4-1g ~/CP2/v2/hpc/xai.sbatch Exp1_A3 && sbatch --dependency=afterany:$J --partition=gpu-4c-l4-1g,gpu-8c-l4-1g ~/CP2/v2/hpc/xai.sbatch Exp2a_A3
   ```
   The CPU job unpacks the archive and runs stage 6 (log `cp2-xai-boundary_<job>.out`, ends with `XAI COMPLETE`); the
   two GPU jobs start after it (log `cp2-xai_<job>.out`). A GPU job that stops (time limit, node failure) continues with
   `sbatch --partition=gpu-4c-l4-1g,gpu-8c-l4-1g ~/CP2/v2/hpc/xai.sbatch <model>`. Download the three
   `~/CP2/environment/data_audit/xai_v2/*_results.tar` files.

12. Step 8, Exp 3 (17 Dec 2026). Pull only when no job that checks code hashes is running, or after checking that the
   pull changes none of the files those jobs hash (the `xai.sbatch` jobs hash every v1 file they import, `train_v2.py`,
   `evaluate_v2.py` and `xai_v2.py`; the Exp 3 commit adds `oversample_v2.py` and `hpc/oversample.sbatch` and edits
   `status_v2.py` and this README). On the login node (one line): smoke, then the training if the smoke job succeeds:
   ```bash
   cd ~/CP2 && git pull && S=$(sbatch --parsable --job-name=a3-exp3-smoke --time=00:40:00 --partition=gpu-4c-l4-1g,gpu-8c-l4-1g ~/CP2/v2/hpc/oversample.sbatch smoke) && sbatch --job-name=a3-exp3 --dependency=afterok:$S --partition=gpu-4c-l4-1g,gpu-8c-l4-1g ~/CP2/v2/hpc/oversample.sbatch train
   ```
   The smoke log (`a3-exp3-smoke_<job>.out`) must end with `EXP 3 SMOKE CHECK: PASS`; the training log
   (`a3-exp3_<job>.out`) ends with `TRAINING COMPLETE | Exp 3 A3`. A run that a job ended before it finished continues
   with the command `status_v2.py` prints (`oversample.sbatch train <run>/last.pt`).
   Evaluation (step 8b), once the training job has succeeded, or submitted at once to wait for it:
   ```bash
   sbatch --dependency=afterok:<training job> ~/CP2/v2/hpc/evaluate_exp3.sbatch
   ```
   The log (`cp2-eval-exp3_<job>.out`) ends with `EVALUATION COMPLETE | Exp 3`; download
   `environment/data_audit/evaluation_v2/exp3_*_results.tar`. If the training job ends before the run finishes,
   the dependency is never met: cancel that job, continue the training, then submit without `--dependency`.

Watch jobs with `squeue -u $USER` or Jobs -> Active Jobs; cancel with `scancel <job id>`.
Use the same GPU type for every classifier run so the comparisons stay fair. Download only small
result files (JSON, npz): downloads cost credit and one download is limited to 1 GB.

## Git

Commit `v2/*.py`, `v2/hpc/*.sbatch`, `v2/README.md` and `v2/requirements_v2.txt`. The v1 code that produced the CP2
main results is tagged `v1-final` (`git checkout v1-final` returns to it). Run outputs live under
`environment/`, which `.gitignore` already excludes.

## Tests (CPU only)

5 Dec 2026:

Smoke PASS for both schedulers; a 3-epoch run on 4 training + 4 validation images that was
interrupted in epoch 2, resumed from `last.pt` and stopped early as expected; `compare_v2.py`
reproduced the v1 A2 and A3 best-epoch validation QWK, macro-F1 and accuracy from their saved files,
and its metric code matched `train_v1.metrics_from_confusion` on 2,000 random confusion matrices.
These tests used random stand-in backbone weights (no internet on the test machine) and tiny subsets:
they check the code paths, not accuracy. The laptop smoke in step 1 is the first real check.

`time_v2.py` (7 Dec 2026): ran on the 4 accepted training images; it opened
only training images, saved only its JSON, and produced every field; `hpc/setup_data.sbatch` passed a
complete mock archive and stopped on a missing image and on a missing archive; `hpc/gpu_check.sbatch`
ran both smokes (PASS) and stopped cleanly when the timing step failed on purpose.

Boundary weight γ 50 (9 Dec 2026): only `train_v2.py` changed (the v1 files are
unchanged). A scripted test recorded the boundary weight of every superpixel call: 50 for A1/A3 and 0 for
A0/A2, in the training path (`train_v1.train_group`) and in the validation path; every checkpoint stores
the weight and resuming with a different weight is refused. Both smoke checks PASS; the A1/A3 superpixels
of the four smoke images all differ from the γ 2 ones. The fit/resume test of the lowest-loss checkpoint
and the GPU-memory records still passes.

Worker processes (10 Dec 2026): only `train_v2.py` and `time_v2.py` changed. On the 8 local images,
worker output equalled the serial output bit for bit (40 items: both superpixel methods, augmented epochs
0–2 and without augmentation, training and validation images; workers use 1 CPU thread, the serial path
4); a worker pass leaves the global CPU random-number state untouched; batches out of order, an unused
batch or another superpixel method stop the run. A 3-epoch A3 run with 2 worker processes and the same run
without workers were identical bit for bit (history, every validation file with logits and
probabilities, and the model, optimizer and scheduler state of every checkpoint). A run stopped inside a
worker pass left no worker process behind, and after resuming it was again identical to the uninterrupted
run. Both smokes PASS with workers; their 8 update losses equal those of the 9 Dec serial smokes. The
`spawn` start method (Windows) gives the same output. `time_v2.py` runs with workers. On this 2-core test
machine 2 workers prepared images 1.3 times faster than the serial path; the SACF speed-up is measured by
`time_v2.py` in `gpu_check.sbatch`.

Synthetic training images (11 Dec 2026): `train_v2.py`, `status_v2.py` and `hpc/train.sbatch` changed and
`hpc/smoke.sbatch` is new (the v1 files are unchanged).
- Without a manifest, a 2-epoch A3 run with the new `train_v2.py` equalled the same run with the Exp 1 code bit for
  bit: every model, optimizer, scheduler and RNG tensor of the three checkpoints, both validation files (logits and
  probabilities included), the history apart from times, and the images and class weights of every update. Only the
  code fingerprint differs, because the file changed.
- With a test manifest of 6 synthetic images (grades 1, 3 and 4, RGB 384 × 384), every epoch contained the 6
  synthetic images in a new shuffled order, and every update used the real + synthetic class weights. The logged
  validation loss equals the loss recomputed from the saved logits with the real-only weights (difference at most
  6 × 10⁻⁸, float32 rounding) and differs from the loss with the real + synthetic weights.
- 19 faulty inputs were refused with a message: 14 faulty manifests (outside the folder, a missing column, empty, an
  APTOS-like or repeated ID, another split or source, grade 5, an image outside the folder, a wrong hash, a copy of a
  real image, two rows with one file, 512 × 512, greyscale), continuing a run with another manifest or with a
  manifest the run did not use, wrong training or monitor weights, and an image changed after loading.
- The smoke with the test manifest passed; with 1 worker process the synthetic images from the workers equalled the
  serial output bit for bit (40 items). Training refused a manifest without its own smoke. A run stopped in epoch 2
  and continued from `last.pt` (the manifest taken from the run) equalled the uninterrupted run bit for bit;
  continuing it with another manifest was refused.
- `status_v2.py` shows the synthetic images of each run and smoke and names the continue job `<variant>-exp2`.
  `train.sbatch` and `smoke.sbatch`, run with a stand-in Python, gave the intended command for every argument form
  and stopped on a missing or wrong manifest.
These tests ran on a CPU with random stand-in backbone weights and tiny subsets: they check the code paths, not
accuracy or speed. The smoke with the real manifest on SACF is the first GPU check.

Evaluation (16 Dec 2026): `evaluate_v2.py` and `hpc/evaluate.sbatch` are new; no other file changed.
- Test project on a CPU: five 2-epoch runs made by `train_v2.py` itself (A0–A3 and A3 with the 6-image test manifest),
  the real APTOS split records, 6 stand-in test images, and the real 507 IDRiD images and records copied from the
  laptop (all 517 hashes passed; cohort counts 502 [164, 23, 163, 91, 61] and 507 [167, 23, 165, 91, 61]).
- The validation reproduction gave logits identical to the saved ones (difference 0 on the CPU). Recomputing every
  test and IDRiD logit one image at a time with separately written preparation code (batches of 2 in the script)
  differed by at most 6 × 10⁻⁷, with no changed prediction. All tables (690 values) and the bootstrap intervals of
  QWK, accuracy, grade-1 recall and referable AUC equal an independent recomputation with scikit-learn; the AUC and
  bootstrap formulas also matched scikit-learn on 3,000 random cases with ties. Two worker processes gave tables
  identical to none.
- The five real runs' records (downloaded from SACF) pass every step-1 check that needs no checkpoint, including the
  replay of the selection and stopping rules.
- 16 faulty inputs were refused with a message: a best checkpoint swapped for another epoch, a wrong recorded epoch,
  `train_v2.py` version or manifest, an Exp 2a run listed without synthetic images, a missing run folder, saved
  validation logits changed by 0.01 (stopped before any test image), an edited history or summary, other library
  versions, another boundary weight, a changed, missing or unuploaded IDRiD image or record, an edited cohort label,
  and a test image changed after its hash record.
- `hpc/evaluate.sbatch` with a stand-in Python: runs without an archive; unpacks a real archive made with the laptop
  command (507 PNG + 10 records, identical to the originals); keeps files that already exist; stops on a missing
  archive, an archive with files outside the IDRiD folders, or a missing Python.

Explanations (17 Dec 2026): `xai_v2.py`, `hpc/xai.sbatch` and `hpc/xai_boundary.sbatch` are new; no other file changed.
- Agreement with v1: the stage code of `xai_v2.py`, run on a CPU with the v1 A3 checkpoint (epoch 21) and boundary weight
  2, against the saved v1 A3 results (laptop GPU). Stage 1: superpixels and rollout ranks identical for all 1,278
  regions of the 5 preview images (rollout scores within 2 × 10⁻⁷). Stage 2: identical pairs and signs for all 3,429
  GAT pairs (sensitivities within 4 × 10⁻⁶). Stage 3: 3,300 of 3,330 interventions had identical inputs and gave the
  same predicted grade (logits within 5 × 10⁻⁵); the other 30 are matched random draws whose candidate order changed
  because two GAT pairs with scores 10⁻⁸ apart swapped ranks (CPU vs GPU rounding). Stage 4 on two test images: the
  same regions, pairs, signs and prediction, 641 and 640 of 666 interventions identical (the rest matched random draws,
  same reason), logits within 4 × 10⁻⁵, live logits within 3 × 10⁻⁶ of the v1 evaluation. Stage 5 on 11 IDRiD images:
  all 440 score rows and 3,440 random-control rows identical. Stage 6 on the same 11 images: all 660 score rows
  identical (weights 0 and 2); with weight 50 the weight-0 rows were again identical to v1 (330/330).
- Test project (the fixture runs of step 6, 6 stand-in test images, the real IDRiD records, 11 IDRiD images with
  their masks, 2 random draws instead of 20 for speed): all stages of both models and stage 6 complete. A run stopped
  with Ctrl+C in stage 3 and killed in stage 4 continued to tables identical to the uninterrupted run (23 tables);
  running a finished target again only checks its files.
- 13 faulty inputs were refused with a message: another boundary weight, other library versions, an unknown model,
  edited reference predictions, a reference logit off by 0.01 with consistent hashes (stopped at that test image,
  nothing saved), another evaluation summary, a changed v1 file, a missing or changed IDRiD record or mask, too little
  free space, stage-1 evidence changed after the stage finished, changed code with results of the old code in the
  folder (kept, not mixed), and a second process on the same folder.
- `hpc/xai.sbatch` and `hpc/xai_boundary.sbatch` with a stand-in Python: the intended command for each model and for
  stage 6; an archive made with the laptop command unpacked with existing files kept; stopped on a wrong or missing
  model name, a missing archive or Python, and an archive with files outside the IDRiD segmentation folders.
- In the test workspace (Python 3.13) the v1 mask-decoder check (`idrid_preprocess_v1.function_hash`, a hash of
  `ast.dump` text) gives another value than under Python 3.12, where the accepted value was confirmed; SACF and the
  laptop run 3.12, so nothing was changed.
These tests ran on a CPU with small subsets: they check the code paths and the agreement with v1, not speed.

17 Dec 2026 (Exp 3, `oversample_v2.py`, CPU):
- Full project records (2,453 training rows): 550 copies (236 / 124 / 190 in grades 1 / 3 / 4), each with the label,
  PNG path and hash of its original; training class weights equal to the weights recorded in the Exp 2a run, float for
  float; monitor weights equal to the real-only weights; the settings fingerprint differs from Exp 1.
- Test project (4 real training images, 4 validation images and 18 distinct stand-in PNGs for the originals the smoke
  reads; formal training restricted to the local images): smoke PASS with one worker process (worker check 96 items,
  copied-row checks 40 items, the three copy-vs-original checks); a 2-epoch run; the same run stopped in epoch 2 and
  continued from `last.pt` gave identical training losses, validation losses and validation logits in both epochs.
- Refused with a message: Exp 3 training with only an Exp 1 smoke; continuing an Exp 3 run with `train_v2.py`;
  continuing an Exp 1 run with `oversample_v2.py`; a copy given its original's augmentation; a wrong hash for an
  original and for a copy; training and continuing after `oversample_v2.py` changed (no matching smoke); a smoke with
  `--variant`.
- `status_v2.py` prints the `oversample.sbatch` command for an unfinished Exp 3 run and the `train.sbatch` command for
  other runs. `hpc/oversample.sbatch` with a stand-in Python: the intended command for smoke, training and continuing;
  "nothing to do" for a finished run; stopped on a wrong argument, a missing argument or a missing Python.

17 Dec 2026 (Exp 3 evaluation, `evaluate_exp3_v2.py`, CPU):
- Real saved outputs (no model run): through the script's scoring functions, the accepted step-6 evaluation's test
  and IDRiD measures of Exp1_A3 and Exp2a_A3 and its 30 Exp2a_A3 - Exp1_A3 bootstrap rows were reproduced exactly; the
  validation measures from the real training npz equal the 12 Dec 2026 comparison (Exp1_A3 QWK 0.8929, Exp2a_A3
  0.8844; Exp2a_A3 - Exp1_A3 mean recall of grades 1/3/4 -0.042 [-0.135, +0.052], QWK -0.0085 [-0.0394, +0.0217];
  both rule conditions not met, as on 12 Dec).
- Evaluation test project (fixture runs and fixture step-6 evaluation, 12 IDRiD images; an Exp 3 fixture run trained
  through `oversample_v2.py`): check-only and full run complete; all 12 model x cohort measures recomputed with
  scikit-learn; 120 bootstrap rows consistent with the metrics; rule table consistent; archive hashes match; worker
  processes 0 vs 2 give identical predictions and bootstrap.
- Refused with a message: training counts different from Exp 2a; wrong accepted-evaluation summary hash; another
  `oversample_v2.py` in the run record; `--run` naming an Exp 1 run; two finished Exp 3 runs without `--run` (with
  `--run`: PASS); only an unfinished Exp 3 run; copied-row record edited in the summary; `evaluate_v2.py` changed;
  best checkpoint changed. `hpc/evaluate_exp3.sbatch` with a stand-in Python: the intended commands; stops on a
  wrong argument, a missing Python or a missing project folder.
