# Third-party file

`train_dreambooth_lora.py` is the Hugging Face diffusers example script, copied unchanged:

- Source: https://github.com/huggingface/diffusers/blob/v0.43.0/examples/dreambooth/train_dreambooth_lora.py
- Release tag v0.43.0, commit 423ab90580b2847998591669b8326f47b6d14d8b
- SHA-256 f0197bdb9b05d47253ba4d2d2aaec228c86297605228c9df4cf7387aabe525b2
  (`hpc/setup_sd.sbatch` checks this value; do not edit the file)
- Licence: Apache License 2.0, Copyright 2025 The HuggingFace Inc. team (full text in `LICENSE-diffusers.txt`)

It needs diffusers 0.43.0 (`check_min_version("0.43.0")`). The example's own `requirements.txt` pins
`peft==0.7.0`; diffusers 0.43.0 itself requires `peft>=0.17.0`, so `../requirements_sd.txt` uses PEFT 0.22.0.
