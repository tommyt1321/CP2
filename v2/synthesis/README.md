# v2 synthesis — LoRA fine-tuning of Stable Diffusion 1.5 (CP2)

This folder makes 512 × 512 copies of the training images, sets up a Stable Diffusion environment and the
SD 1.5 weights on SACF, trains one LoRA per grade (1–4) and draws preview images for every checkpoint.
Generating the synthetic images, filtering them and adding them to the classifier come later.
The v1 files and the classifier code (`v2/train_v2.py`) are not touched; validation and test images are never read.

## Files

| File | Purpose |
|---|---|
| `prepare_512.py` | Laptop. The 2,453 training images at 512 × 512 with the v1 crop/pad rule; checks every image against its v1 384 image. |
| `download_sd15.py` | SACF (inside `setup_sd.sbatch`). SD 1.5 at a fixed commit, file hashes, and a model folder without the safety checker. |
| `preview_lora.py` | SACF (inside `train_lora.sbatch`). Preview images for step 0 and every checkpoint, with a copy check. |
| `requirements_sd.txt` | Package versions of `~/envs/sd`. |
| `hpc/setup_sd.sbatch` | SACF CPU job, once: environment, weights, unpacking and checking the 512 images. |
| `hpc/train_lora.sbatch` | SACF GPU job: one LoRA for one grade, then the previews. |
| `third_party/` | `train_dreambooth_lora.py` from diffusers v0.43.0, unchanged (Apache-2.0; `NOTICE.md` gives source and SHA-256). |

## Settings (in `hpc/train_lora.sbatch`)

| Setting | Value | Short reason |
|---|---|---|
| Base model | `stable-diffusion-v1-5/stable-diffusion-v1-5`, commit `451f4fe1…`, float32 | SD 1.5 works at 512 × 512; fixed commit for reproducibility |
| Safety checker | not downloaded | it blacks out images it flags; must never touch fundus images |
| Instance images | that grade's training images (236 / 646 / 124 / 190) | one LoRA per grade |
| Instance prompt | `A color fundus image in {mild DR / moderate DR / severe DR / proliferative DR} stage.` | differs from the class prompt only in the stage phrase |
| Class images and prompt | all 2,453 training images, `A color fundus image.` | the common fundus look is learned from all real images, not only the grade's few |
| Prior-loss weight | 1.0 | real images and grade images count equally |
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
7. For each grade choose a checkpoint from `previews/overview.jpg`, the `grid_step_*.jpg` files and
   `previews/preview_summary.json`: the latest checkpoint whose previews look like fundus photographs of that
   grade and none of whose previews is flagged as a possible copy.

## Outputs (all under `environment/`, which git ignores)

| Path | Content |
|---|---|
| `environment/synthesis_v2/images_512/`, `images_512_manifest.csv`, `images_512_summary.json` | the 512 images (laptop) |
| `environment/synthesis_v2/sd_env_packages.txt`, `cp2_env_*_setup.txt` | package lists from the setup job |
| `environment/synthesis_v2/lora_data/` | links to the images: `class_all/` and `grade_<g>/` |
| `environment/synthesis_v2/lora_runs/grade<g>_<UTC time>/` | `run_settings.json`, `checkpoint-<step>/` (LoRA weights + optimizer state), `pytorch_lora_weights.safetensors` (last step), `gpu_usage.csv`, `logs/` (TensorBoard), `previews/` |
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
