# v2 synthesis — LoRA fine-tuning of Stable Diffusion 1.5 (CP2)

This folder makes 512 × 512 copies of the training images, sets up a Stable Diffusion environment and the
SD 1.5 weights on SACF, trains one LoRA per grade (1–4), draws preview images for every checkpoint and runs the
grade check (do classifiers trained on real images recognise each LoRA's images as its grade, and at which
checkpoint?). Generating the synthetic training images, filtering them and adding them to the classifier come later.
The v1 files and the classifier code (`v2/train_v2.py`) are not touched. Test images are never read; validation
images are read only by the grade check, to confirm that it reproduces the classifiers' saved validation logits.

## Files

| File | Purpose |
|---|---|
| `prepare_512.py` | Laptop. The 2,453 training images at 512 × 512 with the v1 crop/pad rule; checks every image against its v1 384 image. |
| `download_sd15.py` | SACF (inside `setup_sd.sbatch`). SD 1.5 at a fixed commit, file hashes, and a model folder without the safety checker. |
| `preview_lora.py` | SACF (inside `train_lora.sbatch`). Preview images for step 0 and every checkpoint, with a copy check. |
| `grade_check_generate.py` | SACF (inside `grade_check.sbatch`). Images from chosen checkpoints of every grade LoRA, the same seeds for all, with the copy check. |
| `grade_check_classify.py` | SACF (inside `grade_check.sbatch`). The Exp 1 classifiers grade those images, after reproducing their saved validation logits. |
| `vae_check.py` | SACF (inside `diagnose.sbatch`). Every validation image resampled to 512, and the same image encoded and decoded by the SD 1.5 autoencoder. |
| `vae_check_grade.py` | SACF (inside `diagnose.sbatch`). The Exp 1 classifiers grade both versions; recall per grade with McNemar's test and a bootstrap interval. |
| `guidance_compare.py` | SACF (inside `diagnose.sbatch`). The same checkpoint and seeds at two guidance scales, compared image by image. |
| `check_compare.py` | SACF (inside `grade_check.sbatch` with `--compare-with`). Two graded checks compared image by image on the same seeds and checkpoints. |
| `img2img_generate.py` | SACF (inside `hpc/img2img_check.sbatch` and `hpc/img2img_pool.sbatch`). Img2img images from real training images with the grade LoRAs (grade 1). |
| `img2img_decide.py` | SACF (inside `hpc/img2img_check.sbatch`). Strength rule for grade 1 and the pool size. |
| `border_diag.py` | SACF (inside `hpc/border_diag.sbatch`). Corner statistics of the pools and the real training images; measures only. |
| `review_sheets.py` | SACF (inside `hpc/review_sheets.sbatch`). Numbered contact sheets of the kept images of a filter run, for the visual review. |
| `final_filter.py` | SACF (inside `hpc/final_filter.sbatch`). Grades and filters the generated pools and writes the Exp 2 manifests. |
| `shortcut_check.py` | SACF (inside `hpc/shortcut_check.sbatch`). Shortcut check for Exp 2a: Exp1_A3, Exp2a_A3 and Exp3_A3 grade the grade-2 img2img images of job 9465 (rule in its docstring). |
| `check_sheet.py` | SACF (inside `hpc/check_sheet.sbatch`). Contact sheets of a graded check, grouped by the predicted grade, with real images of the grade. |
| `diagnose_sheet.py` | SACF (inside `diagnose.sbatch`). Two contact sheets (JPG) for a visual check. |
| `requirements_sd.txt` | Package versions of `~/envs/sd`. |
| `hpc/setup_sd.sbatch` | SACF CPU job, once: environment, weights, unpacking and checking the 512 images. |
| `hpc/train_lora.sbatch` | SACF GPU job: one LoRA for one grade, then the previews; `--prior-weight W` sets another prior-loss weight. |
| `hpc/final_generate.sbatch` | SACF GPU job (any 1-GPU L4 partition, 6 h): a pool of images from one grade LoRA at one checkpoint, seeds from 10000. |
| `hpc/img2img_check.sbatch` | SACF GPU job (any 1-GPU L4 partition, 3 h): img2img grade check, strengths 0.25 / 0.5 / 0.75, grades 1-4, then the decision. |
| `hpc/img2img_pool.sbatch` | SACF GPU job (any 1-GPU L4 partition, 6 h): an img2img pool at one strength, in the form `final_filter.py` reads. |
| `hpc/border_diag.sbatch` | SACF CPU job (cpu-8c-cmp, 1 h): `border_diag.py` on the pools (after the filter of 11 Dec rejected most text-to-image images on the border check). |
| `hpc/review_sheets.sbatch` | SACF CPU job (cpu-8c-cmp, 30 min): `review_sheets.py`. |
| `hpc/final_filter.sbatch` | SACF GPU job (8c or 4c L4, 2 h): `final_filter.py` on the pools; writes the manifests. |
| `hpc/shortcut_check.sbatch` | SACF GPU job (8c or 4c L4, 1 h, about 10 min): `shortcut_check.py` on the img2img check (default: job 9465). |
| `hpc/check_sheet.sbatch` | SACF CPU job (15 min): the contact sheets of `check_sheet.py` for a graded check (default: job 9426). |
| `hpc/retrain_prior.sh` | Login node (submits only): the four grade LoRAs with another prior-loss weight, then the grade check after all four. |
| `hpc/grade_check.sbatch` | SACF GPU job: the grade check (generation, then grading). |
| `hpc/diagnose.sbatch` | SACF GPU job: the diagnosis after the grade check (autoencoder check, higher guidance, contact sheets). |
| `third_party/` | `train_dreambooth_lora.py` from diffusers v0.43.0, unchanged (Apache-2.0; `NOTICE.md` gives source and SHA-256). |

## Settings (in `hpc/train_lora.sbatch`)

| Setting | Value | Short reason |
|---|---|---|
| Base model | `stable-diffusion-v1-5/stable-diffusion-v1-5`, commit `451f4fe1…`, float32 | SD 1.5 works at 512 × 512; fixed commit for reproducibility |
| Safety checker | not downloaded | it blacks out images it flags; must never touch fundus images |
| Instance images | that grade's training images (236 / 646 / 124 / 190) | one LoRA per grade |
| Instance prompt | `A color fundus image in {mild DR / moderate DR / severe DR / proliferative DR} stage.` | differs from the class prompt only in the stage phrase |
| Class images and prompt | all 2,453 training images, `A color fundus image.` | the common fundus look is learned from all real images, not only the grade's few |
| Prior-loss weight | 1.0 (10 Dec runs); 0.1 for the retraining of 11 Dec (section below) | real images and grade images count equally |
| LoRA rank | 8 (1.59 M parameters, 0.19% of the UNet) | a new image domain needs more than the default 4; still small |
| Learning rate | 1e-4, constant, no warm-up | the diffusers LoRA example for SD 1.5 at batch 1 |
| Batch | 1 instance + 1 class image per step | as in that example |
| Steps | up to 6,000, a checkpoint every 500 | the step is chosen afterwards from the previews |
| Precision, seed | float16 mixed precision (LoRA weights in float32), seed 42 | memory and speed on the L4 |
| Previews | seeds 0–7, 30 sampling steps, guidance 7.5, the model's own scheduler | same seeds at every step |
| Copy check | DenseNet121 (ImageNet) features, cosine similarity to the grade's training images; flag above the 99th percentile of the real-real nearest-neighbour similarity | a preview that is nearly a training image shows the LoRA has started to copy |

Licence: SD 1.5 is under the CreativeML OpenRAIL-M licence ("intended for research purposes only"; its use
restrictions include providing medical advice or interpreting medical results). Here the synthetic images are
only extra training data for a research classifier.

## Steps

1. Laptop, from `C:\CP2` (about 20–30 min; the originals in `train_images/` are only read):
   ```
   .venv\Scripts\python v2\synthesis\prepare_512.py
   ```
   It must end with `PREPARE 512: PASS | 2453 images | per grade [1257, 236, 646, 124, 190]`.
2. Laptop, Git Bash: pack the images (about 0.65 GB) and upload `cp2_synthesis_512.tar` with
   Files -> Home Directory -> Upload:
   ```bash
   mkdir -p /c/CP2_upload && tar -cf /c/CP2_upload/cp2_synthesis_512.tar -C /c/CP2 environment/synthesis_v2
   ```
3. Laptop: commit and push `v2/synthesis/`. SACF login node: `cd ~/CP2 && git pull`.
4. SACF login node: `sbatch ~/CP2/v2/synthesis/hpc/setup_sd.sbatch`. The log
   (`~/CP2/environment/hpc_logs/cp2-setup-sd_<job>.out`) must end with `SETUP SD PASS`. It installs
   `~/envs/sd` on top of `~/envs/cp2` (nothing is installed into `~/envs/cp2`; the job checks its package list
   before and after), downloads about 4.3 GB of weights to `~/models` and checks all 2,453 images. If the log
   says the internet is blocked on the CPU node, submit it on a GPU node:
   `sbatch --partition=gpu-2c-l4-1g --gpus=1 ~/CP2/v2/synthesis/hpc/setup_sd.sbatch`.
5. SACF: check job (grade 3, 200 steps; about 10–20 min, an estimate):
   ```bash
   sbatch --job-name=lora-check ~/CP2/v2/synthesis/hpc/train_lora.sbatch 3 200 100
   ```
   The log gives seconds per step, the peak GPU memory and the copy-check numbers, and ends with
   `LORA JOB DONE`. Download `previews/overview.jpg` (one row per step: 0, 100, 200) from the run folder.
6. SACF: the four LoRAs (independent of the classifier runs; they can run at the same time as Exp 1):
   ```bash
   sbatch --job-name=lora-g1 ~/CP2/v2/synthesis/hpc/train_lora.sbatch 1
   sbatch --job-name=lora-g2 ~/CP2/v2/synthesis/hpc/train_lora.sbatch 2
   sbatch --job-name=lora-g3 ~/CP2/v2/synthesis/hpc/train_lora.sbatch 3
   sbatch --job-name=lora-g4 ~/CP2/v2/synthesis/hpc/train_lora.sbatch 4
   ```
   A run that stops early continues from its last checkpoint:
   `sbatch --job-name=lora-g2 ~/CP2/v2/synthesis/hpc/train_lora.sbatch 2 6000 500 environment/synthesis_v2/lora_runs/<run>`.
7. Look at `previews/overview.jpg`, the `grid_step_*.jpg` files and `previews/preview_summary.json` of every
   run. The four runs of 10 Dec 2026: framing artifacts at step 500, realistic and varied fundus images at
   1000–1500, and from about 2500 the images of a grade collapse towards one style; no preview was flagged as a
   possible copy. Checkpoints 1000, 1500 and 2000 go to the grade check.
8. Grade check (about 1 h on the L4 with 100 images per grade and checkpoint, an estimate from the preview speed
   of about 2.2 s per image):
   ```bash
   sbatch ~/CP2/v2/synthesis/hpc/grade_check.sbatch
   ```
   The log (`~/CP2/environment/hpc_logs/cp2-gradecheck_<job>.out`) ends with `GRADE CHECK DONE`. It holds the
   whole result: per grade and checkpoint the agreement, the control and the tests, then each classifier
   separately, then the copy check. If the grading part stops, the images are kept and only the grading runs again:
   `sbatch ~/CP2/v2/synthesis/hpc/grade_check.sbatch grade environment/synthesis_v2/grade_check/check_<job>`.

## Grade check (in `hpc/grade_check.sbatch`)

| Setting | Value | Short reason |
|---|---|---|
| LoRA runs | `grade1_20261210_065336`, `grade2_20261210_073223`, `grade3_20261210_080826`, `grade4_20261210_084427` | the four runs of 10 Dec 2026 |
| Checkpoints | 1000, 1500, 2000 | the range the previews left (step 7) |
| Images | 100 per grade and checkpoint (first argument), seeds 1000–1099 | the same seeds everywhere, so every comparison is paired; the previews used seeds 0–7 |
| Sampling | each run's instance prompt, 30 steps, guidance 7.5, 512 × 512, the model's own scheduler | the preview settings |
| Classifiers | the four Exp 1 runs (A0 `run_20261209_174545_c44a43`, A1 `run_20261209_174545_5d4ac2`, A2 `run_20261209_174542_e91431`, A3 `run_20261209_174545_aae753`) at their kept checkpoints, and their ensemble (mean of the four softmax probabilities) | trained on real training images only; one classifier's own bias (e.g. towards grade 3) is shown by the per-classifier results |
| Image preparation | 512 → 384 with Pillow LANCZOS, then the validation preparation of `train_v2.py` (no augmentation, boundary map and superpixels with the v2 boundary weight), batches of 2 | what the classifier sees; the resize planned for synthetic training images |
| Reproduction check | the first 4 validation images through the same path; logits within 1e-3 of the saved `validation_epoch_XXXX.npz` | grading stops if the classifiers are not reproduced |
| Measures | agreement (share of a grade's images predicted as that grade), control (share of the other grades' images predicted as that grade), ratio to the classifier's real validation recall, QWK between LoRA grade and predicted grade (grades weighted equally) with the same QWK on real validation images as reference | the real numbers come from the saved validation files (no rerun) |
| Tests (ensemble) | agreement > control: Fisher's exact test, one-sided; agreement vs the real recall: Fisher's exact test, two-sided; checkpoints of one grade: McNemar's exact test on the paired seeds | exact tests, no approximation for 100 images |
| Decision (fixed 10 Dec 2026, before any result; α 0.05) | PASS: agreement above control and not significantly below the real recall; WEAK: above control but significantly below the real recall; FAIL: not above control; HIGH (flag): significantly above the real recall. Checkpoint per grade: among PASS checkpoints (else WEAK) the highest agreement, or the earliest checkpoint not significantly different from it | a classifier trained on real images should recognise good generated images about as often as real validation images; much more often points to copied training images (Shmelkov et al., 2018, GAN-test); earlier checkpoints gave more varied previews |

Outputs in `environment/synthesis_v2/grade_check/check_<job>/`: `g<grade>_s<step>/seed_<seed>.png`, `generated.csv`
(one row per image: prompt, seed, LoRA file hash, nearest training image and its cosine similarity),
`generate_summary.json`, `predictions.csv` (one row per image and grader: predicted grade and the five
probabilities), `grade_check_summary.json`, `gpu_usage.csv`.

## Diagnosis after the grade check (in `hpc/diagnose.sbatch`, added 11 Dec 2026)

The grade check (job 9394) gave FAIL for grades 1 and 3 and WEAK for grades 2 and 4, and most images were graded 0.
The diagnosis has two independent parts:

| Part | What | Reading (fixed 11 Dec 2026, before the run) |
|---|---|---|
| Autoencoder | all 527 validation images: 384 → 512 (LANCZOS) = "resampled"; the same image encoded (mean of the latent) and decoded by the SD 1.5 autoencoder = "vae" (encoder float32, decoder float16 as in generation, one image per call); both graded like the synthetic images | a grade LOSES its signs in the autoencoder if the ensemble's recall on "vae" is lower than on "resampled" with McNemar's exact p < 0.05; then no LoRA can make that grade recognisable and retraining it is not worth the cost |
| Guidance | all four LoRAs at checkpoint 1000, seeds 1000–1099, guidance 15 (first argument) instead of 7.5; graded with the unchanged grade-check scripts and rule; compared seed by seed with job 9394 | the step fixed for WEAK grades on 10 Dec: a grade that reaches PASS uses the higher scale; a WEAK grade can only be used with the per-image filter |

Command: `sbatch ~/CP2/v2/synthesis/hpc/diagnose.sbatch` (or `... diagnose.sbatch 12.5` for another scale).
Outputs in `environment/synthesis_v2/diagnose/diag_<job>/`: `vae/` (images, `vae_images.csv`, `vae_predictions.csv`,
`vae_grade_summary.json`), `guidance_<scale>/` (as a grade-check folder, plus `guidance_compare.json`),
`sheet_vae.jpg` and `sheet_guidance.jpg` (small, to download for a visual check), `gpu_usage.csv`.

## Retraining with prior-loss weight 0.1 (added 11 Dec 2026)

Why: with weight 1.0 the grade check gave FAIL for grades 1 and 3 and WEAK for grades 2 and 4, most images were
graded 0, and the share graded 0 grew with training steps. The diagnosis showed that the SD 1.5 autoencoder keeps
what the classifiers use to recognise every grade, so the failure lies in what the LoRAs learned. With weight 1.0 the
class images (all 2,453 training images, 51% grade 0) carry half of every update; weight 0.1 (Zhang et al., 2025)
lets the grade's own images dominate. Only this setting changes. The step cap is 3,000 instead of 6,000 (the
previews at weight 1.0 collapsed to one style from about step 2,500), which does not change the checkpoints up to
3,000 (constant learning rate, no warm-up).

Command (login node; it only submits jobs): `bash ~/CP2/v2/synthesis/hpc/retrain_prior.sh` (weight 0.1, 3,000 steps).
It submits the four LoRA jobs (`train_lora.sbatch --prior-weight 0.1 <grade> 3000`; run folders
`grade<g>_prior0.1_<UTC time>`) and the grade check with `--lora-prior 0.1 --compare-with
environment/synthesis_v2/grade_check/check_9394`, which waits until all four LoRA jobs have ended successfully. The
grade check is unchanged otherwise (checkpoints 1000, 1500 and 2000, seeds 1000–1099, guidance 7.5, the rule of 10
Dec), so each grade and checkpoint differs from job 9394 only in the prior-loss weight, and `check_compare.py`
compares them image by image (McNemar's exact test). If a LoRA job fails, the grade check stays pending: cancel it
with `scancel <job>`.

## Exp 2 training images (added 11 Dec 2026)

Chosen by the grade-check rule on job 9426 (prior-loss weight 0.1): grade 3 at checkpoint 1000 (WEAK, so only with the
per-image filter) and grade 4 at checkpoint 1500 (PASS). Grade 1 failed every text-to-image check; its images come
from img2img (steps 1b and 1c). The amounts include grades 1, 3 and 4 (2a doubles them, 2b raises them to 646).
1. One pool per grade: `sbatch --job-name=pool-g3 ~/CP2/v2/synthesis/hpc/final_generate.sbatch
   grade3_prior0.1_20261211_040256 1000 <images>` and the same for `grade4_prior0.1_20261211_042313 1500 <images>`
   (guidance 7.5, 30 steps, 512 px, seeds from 10000, so no seed of the grade checks or previews is reused).
1b. Grade 1, img2img check: `sbatch ~/CP2/v2/synthesis/hpc/img2img_check.sbatch`. Each grade's real training images
   (100 per grade, fixed random order) are noised to a strength of 0.25, 0.5 or 0.75 and denoised with the grade's
   LoRA (prior-loss weight 0.1, checkpoint 1000 for every grade), seeds 2000-2099, the same source and seed at every
   strength (SDEdit, Meng et al., 2022; strengths from DA-Fusion, Trabucco et al., 2024, without 1.0, which the
   text-to-image checks cover). Grades 2-4 give the control of the grade check. The grading is the unchanged grade
   check (its "step" column is strength x 1000). Strength rule, fixed 11 Dec before any result: strengths that are
   PASS and not HIGH (else WEAK and not HIGH; HIGH = agreement significantly above the real validation recall, read
   as copies of the training images the classifiers have seen); among them the highest share of images that would
   pass all three filters of step 2 (a tie to the higher strength); pool size = needed / that share x 1.2. No
   eligible strength: Exp 2 without grade 1 (limitation). Look at `img2img_sheet.jpg` (source and all strengths).
1c. Grade 1 pool at the chosen strength: `sbatch --job-name=pool-g1 ~/CP2/v2/synthesis/hpc/img2img_pool.sbatch
   grade1_prior0.1_20261211_033319 1000 <strength> <images>` (sources reused in turn, seeds from 10000).
2. `sbatch ~/CP2/v2/synthesis/hpc/final_filter.sbatch "2a:1=236,3=124,4=190;2b:1=410,3=522,4=456" <pool> <pool>
   <pool>` (without grade 1 if it failed: `"2a:3=124,4=190;2b:3=522,4=456"`). Rules,
   fixed before generation: the ensemble predicts the LoRA's grade; the nearest-training cosine is not above the
   grade's real-real median (copy); the non-black share of the corners outside the inscribed circle is not above the
   99th percentile of the 2,453 real training images (border). Kept images are used in seed order, so 2a is the first
   part of 2b. If a grade has too few kept images, the job stops and says so: generate another pool with another first
   seed and pass all pools.
2b. Background mask (added 11 Dec 2026, a deviation from the rules above): the first filter run stopped because
   3,886 of 3,900 grade-3 and 1,831 of 1,950 grade-4 text-to-image images failed the border check; `hpc/border_diag.sbatch`
   (job 9476) showed image content in their corners (median corner max(R, G, B) about 100), not dark grey. With
   `final_filter.sbatch --mask-background "<manifests>" <pools>` every pool image (all grades) is resized to 384 and
   set to 0 outside the inscribed circle, as the real images are padded with 0; it is graded, checked and written in
   that form, the copy cosine is recomputed on it, and a rim check (bright, not red-dominant pixels in the ring
   0.46-0.50 x size, 99th percentile of the real training images) catches a coloured ring inside the circle.
2c. Visual review (added 12 Dec 2026, the "visual spot check" of the plan): the kept sheet of job 9480 showed images
   with two optic discs (grade 4 about 5 of 16, grade 3 2 of 16). `sbatch ~/CP2/v2/synthesis/hpc/review_sheets.sbatch
   environment/synthesis_v2/final/final_9480 1=240,3=192,4=333` prints the first kept images per grade, numbered in the
   order the manifests use them. Criterion, fixed before the review: an image with two or more optic discs is excluded.
   The excluded id_codes go into a CSV (id_code, reason) in `v2/synthesis/exclusions/`, and the filter is run again
   with `final_filter.sbatch --mask-background --exclude <csv> "<manifests>" <pools>`; the next kept images take the
   places of the excluded ones.
3. Look at `sheet_kept.jpg` and `sheet_rejected.jpg`, then the smoke and training with the manifest (v2 README,
   step 5).

## Shortcut check for Exp 2a (added 18 Dec 2026)

The img2img images of job 9465 often show a "cracked" optic disc in every grade, and Exp 2a added synthetic images
to grades 1, 3 and 4 only. `sbatch ~/CP2/v2/synthesis/hpc/shortcut_check.sbatch` grades the 300 grade-2 images of
that check (prepared like the Exp 2a synthetic training images: `final_filter.prepare` with the background mask)
and their 100 real source images with Exp1_A3, Exp2a_A3 and Exp3_A3 (kept checkpoints pinned by SHA-256). Rule,
fixed 18 Dec 2026 before any result: outcome = predicted grade 1, 3 or 4; primary = Exp2a_A3 minus Exp3_A3 on the
300 images (same extra rows and class weights, only the synthetic content differs); 95% interval of a paired
bootstrap over the 100 sources (10,000 resamples, seed 42); lower bound > 0 = shortcut supported, interval with 0 =
no evidence, upper bound < 0 = opposite direction. Secondary: Exp2a_A3 minus Exp1_A3. Each strength, the source
images and McNemar's test are context only. Outputs: `predictions.csv`, `shortcut_summary.json`,
`shortcut_report.txt`, `sheet_shortcut.jpg`.

## Outputs (all under `environment/`, which git ignores)

| Path | Content |
|---|---|
| `environment/synthesis_v2/images_512/`, `images_512_manifest.csv`, `images_512_summary.json` | the 512 images (laptop) |
| `environment/synthesis_v2/sd_env_packages.txt`, `cp2_env_*_setup.txt` | package lists from the setup job |
| `environment/synthesis_v2/lora_data/` | links to the images: `class_all/` and `grade_<g>/` |
| `environment/synthesis_v2/lora_runs/grade<g>_<UTC time>/` | `run_settings.json`, `checkpoint-<step>/` (LoRA weights + optimizer state), `pytorch_lora_weights.safetensors` (last step), `gpu_usage.csv`, `logs/` (TensorBoard), `previews/` |
| `environment/synthesis_v2/grade_check/check_<job>/` | the grade check (step 8) |
| `environment/synthesis_v2/diagnose/diag_<job>/` | the diagnosis after the grade check |
| `environment/synthesis_v2/img2img_check/check_<job>/` | the grade 1 img2img check: images, grading, `img2img_decision.json`, `img2img_sheet.jpg` |
| `environment/synthesis_v2/final_pools/pool_g<g>_s<step>_[img2img_]<job>/` | the Exp 2 pools |
| `environment/synthesis_v2/final/final_<job>/` | the Exp 2 images (384 px) and manifests |
| `environment/synthesis_v2/shortcut_check/shortcut_<job>/` | the shortcut check for Exp 2a |
| `~/models/` | the SD 1.5 files, `sd15_lora_base/` and the download record with SHA-256 |

Storage on SACF: about 4.3 GB weights, 1–2 GB environment, 0.65 GB images (plus the tar until it is deleted
with `rm ~/cp2_synthesis_512.tar` after `SETUP SD PASS`), about 20 MB per checkpoint (about 1 GB for 4 × 12)
and about 0.2 GB of previews. The setup job prints the free space.

## Tests (CPU only, 10 Dec 2026)

- `prepare_512.py` on 4 real originals (the accepted smoke images): the rebuilt square resized to 384 equals the
  v1 function's output and the stored 384 PNG pixel for pixel, and the crop boxes equal the v1 manifest; a
  changed stored 384 PNG stops the script.
- `download_sd15.py` (the test machine cannot reach Hugging Face, so the download was replaced by a local copy
  of a tiny random model with the same layout): files checked and hashed; the model folder without the safety
  checker loads and generates; an unexpected file stops it. With the safety checker listed in
  `model_index.json` but not downloaded, loading fails — the reason for the separate model folder.
- `hpc/setup_sd.sbatch` (internet check and download replaced as above, a 2,453-image test archive): PASS; a
  second run without the archive PASS; a changed image, an edited training script and a blocked internet each
  stop the job with a message; the base environment's package list was unchanged.
- `hpc/train_lora.sbatch` and `preview_lora.py` on the tiny random model (64 × 64, CPU, 4 steps, a checkpoint
  every 2 steps): training with prior preservation, checkpoints, final weights, the training script's own final
  reload, previews for steps 0/2/4 with the copy check; loading a checkpoint changes the previews and unloading
  restores the base model exactly; a run continued from `checkpoint-4` to 6 steps.
- Not tested here: the real SD 1.5 weights, the GPU, float16 and the download — the check job (step 5) does that.
- Grade check (10 Dec 2026, CPU): `hpc/grade_check.sbatch` end to end on the tiny model (two LoRA runs as grades 2
  and 3, checkpoints 2 and 4, 3 seeds, 400 × 400 images so that the resize to 384 runs, 2 sampling steps) with four
  untrained A0–A3 classifiers whose validation files were written by `train_v2.evaluate` on the 4 local validation
  images: the reproduction check gave the saved logits exactly; a single-image path written separately (resize,
  boundary map, superpixels, model) gave the graded logits within 2e-5; grading only on the same images gave the
  same predictions; agreement, control, counts and QWK recomputed from `predictions.csv` matched, the measures
  matched scikit-learn on 500 random cases, and the two exact tests matched SciPy on 3,000 random tables and all
  discordant counts below 60; the two-sided test matched SciPy on 4,000 random tables. The decision: fixed cases
  for PASS/WEAK/FAIL and the checkpoint choice, and the whole grading step with designed predictions of known
  outcome (all four outcomes and the earlier-checkpoint choice). Each failure case stopped the job without a summary: a logit changed by 0.01, a wrong
  boundary weight, classifiers validated on other images, an unfinished run, a variant twice, a grade twice, a
  missing checkpoint, a folder that already holds images, a folder that is already graded.
- Not tested here: the GPU and the real classifiers and LoRAs — the first SACF run does that (its reproduction
  check compares with the real validation files).
- Diagnosis (11 Dec 2026, CPU): `hpc/diagnose.sbatch` end to end on the tiny model (4 local validation images,
  400 × 400, two LoRA runs at checkpoint 2, 3 seeds, guidance 15, the graded test folder as reference). The resampled
  images equal an independent LANCZOS resize byte for byte, and the decoded images and the PSNR equal an independent
  encode–decode. With designed classifier outputs (the decoded grade 1 and 4 images graded 0) the recalls, losses,
  McNemar counts and readings came out as designed; the bootstrap interval equals an independent implementation.
  The guidance comparison and both contact sheets ran. One finding: on the CPU the tiny random model gave visibly
  different decoded images for the same values in another memory layout, so the script makes the input contiguous
  and encodes one image per call; on the real model such differences are expected at rounding level only.
- Retraining option (11 Dec 2026, CPU): `hpc/train_lora.sbatch` on the tiny model with `--prior-weight 0.1`: run
  folder `grade2_prior0.1_<time>`, `run_settings.json` records 0.1, training, checkpoints and previews as before.
  Without the option and with `--prior-weight 1.0` the LoRA weights were identical bit for bit (checkpoints 2 and 4
  and the final weights) and weight 0.1 gave different weights, so the option reaches the training and changes
  nothing else. Caps of 4 and 6 steps gave identical checkpoints 2 and 4; a run continued from 4 to 6 steps equalled
  a fresh 6-step run; continuing a 0.1 run with weight 1.0 was refused; a missing, zero or non-numeric weight
  stopped the job. `hpc/grade_check.sbatch 3 --lora-prior 0.1 --compare-with <check>` (two grades) chose the most
  recently finished 0.1 run per grade, skipping an older run and an unfinished one, then generated, graded and
  compared; a weight without runs, a missing comparison folder, a missing value and an unknown option each stopped
  it, and the old form without options still works. `check_compare.py` on designed predictions (3 checkpoints x 4
  grades x 100 seeds) matched an independent computation (McNemar p within 4.4e-16 of SciPy). `hpc/retrain_prior.sh`
  with a stand-in `sbatch`: four LoRA jobs, then the grade check with `afterok` on all four; a wrong weight, fewer
  than 2,000 steps, a missing reference and a failed submission each stopped it.
- Contact sheets (11 Dec 2026, CPU): `check_sheet.py` on the tiny-model check (two panels): one row of real
  validation images of the grade, one row per predicted grade with seed, prediction and probability labels, an
  empty row marked "no image predicted"; a missing checkpoint folder and an ungraded folder each stopped it.
  `hpc/check_sheet.sbatch` with a stand-in Python passed the default and a given check folder.
- Exp 2 images (11 Dec 2026, CPU): `hpc/final_generate.sbatch` on the tiny model wrote two pools in the grade-check
  format (seeds from 10000; 10050 when given). `final_filter.py` on designed pools (14 grade-3 and 12 grade-4 images
  made from real images, with designed wrong predictions, copy values and white rims): every image's reasons matched an
  independent computation, the manifests were nested (2a = first part of 2b), every written image equals the 512 ->
  384 LANCZOS resize of its pool image, and `train_v2.load_synthetic` accepted the manifest. Too few kept images, an
  output folder outside `environment/synthesis_v2`, the same pool twice and two identical synthetic images each
  stopped it. The job scripts, run with a stand-in Python, passed their arguments and stopped on bad ones.
- Grade 1 img2img (11 Dec 2026, CPU, tiny model, grades 1 and 2 relabelled from the test images): `hpc/img2img_check.sbatch`
  ran end to end (generation, unchanged grading, decision, sheet). Two images re-generated by a direct diffusers call
  matched within 1 grey level (batch of 2 vs 1); the source order, the pairing (same source and seed at every
  strength) and the step column (strength x 1000) were checked. `img2img_decide.py` on seven designed checks chose
  the expected strength each time (highest usable share, tie to the higher strength, WEAK only without PASS, HIGH
  excluded, failure, zero usable share), with usable shares equal to an independent computation and the expected pool
  sizes. `hpc/img2img_pool.sbatch` wrote a pool that `final_filter.py` read; with designed predictions it wrote nested
  manifests that `train_v2.load_synthetic` accepted. Bad arguments (strength outside 0-1, too many images per set,
  two runs in a pool, an existing folder, an unknown run or checkpoint) stop the jobs.
- Border diagnosis (11 Dec 2026, CPU): `hpc/border_diag.sbatch` on two designed pools and the tiny-model img2img pool;
  its share of corner pixels above 7 equalled `final_filter.py`'s value for all 26 designed images (difference 0); the
  sheet shows each image, a x8 brightened copy and the non-black corner pixels in red.
- Background mask (11 Dec 2026, CPU): `final_filter.py --mask-background` on designed pools (25 images: retina filling
  the frame, a light-blue ring inside the circle, normal images; designed wrong predictions). The grading dataset handed
  out the masked 384 images; every recomputed copy cosine equalled an independent DenseNet121 computation (< 1e-4);
  corner share 0 after the mask; rim shares and reasons equalled an independent computation; every ring image failed
  the rim check; without the mask the full-frame images failed the border check; written images equal the masked
  LANCZOS resize; manifests nested; `train_v2.load_synthetic` accepted the manifest with the new columns. The earlier
  filter tests (no mask, img2img pool) gave the same results as before. A stopped run now also writes
  `pool_decisions.csv` and `sheet_rejected.jpg`.
- Visual review and exclusion (12 Dec 2026, CPU): `hpc/review_sheets.sbatch` on the masked designed filter output listed
  the first kept images per grade in manifest order with the right "used" flags and numbers; `final_filter.py --exclude`
  removed the three listed images (reason "visual") and the manifest took the next kept images, as computed
  independently; `train_v2.load_synthetic` accepted it; an unknown or twice-listed id_code stops the run. The earlier
  filter tests gave the same results as before; the job script passes both options in either order.
- Shortcut check (18 Dec 2026, CPU, test project with three finished fixture A3 runs standing in for Exp1, Exp2a and
  Exp3, and a designed check folder: 2 seeds x 3 strengths of grade-2 images with a coloured ring outside the
  circle, plus a grade-1 row). The run completed; the reproduction check gave the saved validation logits back
  exactly; every probability equalled an independent recomputation (own resize and mask, which equals
  `final_filter.prepare` pixel for pixel, then the model one image at a time; largest difference 5e-7, the rounding of
  the CSV); shares, counts, bootstrap intervals, McNemar counts and p-values and readings equalled an independent
  computation; 0 and 1 worker processes gave identical outputs. The measures on designed outcome arrays (planted
  differences +0.20, 0 and -0.15) gave the expected readings, equal to a loop implementation, and the source-level
  bootstrap was wider than an image-level one for correlated strengths. Refused with a message: a wrong pinned
  checkpoint hash, a run with other extra training rows in a slot, a changed image file, a seed missing a strength,
  a source that is not a grade-2 training image, two seeds with one source, an output folder that is not empty or
  outside `environment/synthesis_v2`. The job script, run with a stand-in Python, passed its arguments and stopped on
  a missing check folder, a missing environment, a failed check and two arguments.
