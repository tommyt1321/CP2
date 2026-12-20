# Retina Insight · local Gradio workbench

Retina Insight is the web prototype of the CP2 project. It grades one colour fundus photograph with the frozen A3 checkpoint (epoch 21) from the local project and shows the two explanation views. It runs on this computer only, does not train a model and needs no second copy of the datasets. It is a research prototype, not a diagnostic tool.

## Start on Windows (Git Bash)

The app lives in `retina_ui_v2/` of the CP2 project. It needs the project's virtual environment (`.venv`), the A3 run folder and the processed images, which are kept outside Git (see the project README).

1. Build the upload check once (see **Upload check** below).
2. Open Git Bash in the project and run:

   ```bash
   cd /c/CP2
   source .venv/Scripts/activate
   python retina_ui_v2/app.py --check
   ```

   This builds the interface, loads the accepted epoch-21 A3 checkpoint and loads the upload check (see **Upload check** below, which is built once first). It decodes no images and performs no inference. Expected final line: `RETINA UI V2 INPUT CHECK: PASS | A3 epoch 21 | Images decoded: 0`.

   If Gradio is missing, the included `python retina_ui_v2/setup_ui.py` uses the original version-constrained setup (Gradio 6.31.0). It refuses to replace an existing different Gradio version or upgrade an installed dependency. Resolve a version conflict before proceeding.
3. After the check passes, verify one fixed APTOS training image on the deployment GPU:

   ```bash
   python retina_ui_v2/app.py --verify
   ```

   The existing scientific check compares the exact preprocessing pixels with the canonical 384 × 384 image, then verifies the displayed grade and five probabilities against a direct forward pass. It checks frozen parameters and upstream file hashes. No cohort is re-evaluated. Each check saves a **new** timestamped report under `environment/data_audit/retina_ui_v2/`. These reports contain no uploaded pictures.
4. When verification passes, launch:

   ```bash
   python retina_ui_v2/app.py
   ```

   Open the localhost URL printed by the terminal (default `http://127.0.0.1:7860`). Use `--port 7862` if needed. Stop the server with Ctrl+C. The local project and CUDA-enabled environment must already be present. The interface intentionally stops on a failed checkpoint or software check. There is no demo-model fallback.

## Upload check (images that do not look like fundus photographs)

A five-grade classifier gives one of its five grades to any picture. Before an image can be analysed, the app therefore compares it with the training photographs: the distance from the image's A3 feature (the final normalised CLS vector that enters the grade layer, L2-normalised) to its 2nd-nearest training feature. If the distance is above the threshold, the image is not graded and the app explains why. The method is the deep nearest-neighbour score of Sun, Ming, Zhu and Li (2022, ICML, PMLR 162, 20827-20840). The threshold keeps 95% of the 527 validation images and uses no non-fundus images. `k = 2` follows Sun et al.'s scaling of k with the training-set size. The check measures similarity to the training images. It does not establish that an image is clinically gradable.

Build it once, before the first `--check`, from the CP2 root (about one hour on the laptop GPU, and finished parts are reused if the run stops):

```bash
python retina_ui_v2/gate_build.py
```

It computes the features of the 2,453 training images (the bank) and the 527 validation images, fixes the threshold, and only then scores the 524 APTOS test images, the 502 IDRiD primary images and the two app samples. Test and IDRiD logits must agree with the saved A3 evaluation tables (within 5e-4, no changed prediction). Expected final line: `GATE BUILD DONE | threshold … | kept: validation …/527, APTOS test …/524, IDRiD …/502 | … min`. Outputs in `environment/data_audit/retina_ui_v2/gate_v1/`: `gate_bank_v1.npz`, `gate_summary_v1.json`, `gate_scores_<time>.csv` (no pixels). A completed build is never replaced, and the app refuses to start if the bank, threshold, checkpoint or `fundus_gate.py` no longer match the build.

To test non-fundus pictures with the fixed threshold, put them in one folder and run the command below. Use PNG or JPEG files with no people in them. Use screenshots or exported copies, because phone photos with EXIF rotation stop at the file checks.

```bash
python retina_ui_v2/gate_build.py --nonfundus environment/nonfundus_test
```

It passes every file through the same file checks and upload check as the app and writes `nonfundus_<time>.csv/.json` next to the build. File names, hashes, outcomes and scores are recorded, but no pixels.

## First live acceptance

- Open **Use a sample → IDRiD sample → Analyse image**. If the local sample is missing, upload the original JPEG from the **segmentation testing** set, not a screenshot or a 384-pixel export. The saved localisation result for that exact study image predicts **grade 3**. Treat this as a cross-check, not its reference grade. The local reference grade is not needed to run the app.
- **Grade:** confirm the grade, its plain description (International Clinical Diabetic Retinopathy scale, Wilkinson et al., 2003) and all five probabilities appear. Percentages are rounded independently. NPDR means non-proliferative diabetic retinopathy. The APTOS sample (if available) is `000c1434d8d7`, a training illustration, never evidence of held-out performance.
- **Regional relevance:** move **Map strength** down and up. The photograph shows through as the colours fade, and the setting carries over to **View larger**. Switch **Whole image → Retina only → Whole image**. Only the displayed overlay should change. The original model input and all scores stay the same. An unavailable or flagged footprint disables the filtered view and gives the reason. The method uses the existing `experiments/aptos_fov_v1/fov_regions.py` function. It does not use the supplementary resegmentation experiment.
- **Region relationships:** point at, or select, a row in either table. The same link is outlined in white on its map, and a second click clears it. **View larger** opens the map with the current outlines and highlight. Esc or Close returns to the button. Turn **Show region outlines** on, then off. It starts off for each new result. Both signed panels show the same links, dots and rank numbers throughout. Turning it on traces the actual superpixels on the full model input, including the black padding. The count beside the control comes from this analysis. Each dot represents a region. The number by a link is its rank in that sign's table, and the two region IDs are in the same row. Boundary lines are not lesion outlines. The grade, table values and separate retinal-field display stay unchanged. If the region grid is missing or incompatible, the original signed views remain available without the switch enabled. An empty sign stays empty.
- **Responsive layout:** the workspace uses light surfaces and dark text with either browser theme. The three equal-width result tabs stay below the fixed header while scrolling through a result. On narrow screens the labels shorten to Grade, Relevance and Relationships, and the destinations keep their full names. On desktop the grade and probability cards have equal height and their headings align. Check both tables, the fixed footer and the About window at desktop and phone widths. Descriptions and filenames may wrap, but control labels, percentages and region pairs should fit on one line.
- **Action feedback:** the ring appears at the centre of the viewport. Choosing a file opens the native picker. Cancelling leaves the previous result in place. Selecting a file, loading a sample, analysing, and clearing wait for their own Gradio response. Tabs and the two equal-size relevance controls give brief feedback without a fixed delay or a new analysis. Model notes open in the centre of the viewport and scroll internally if needed. A reported transport error releases the overlay and offers a fresh workspace.
- **Upload check:** upload a photograph that is not a fundus image (a landscape, an object or a screenshot, with no people). The app should show **Image not accepted** with the explanation and no grade. Both samples should remain available unless the build summary reports otherwise.
- **Error recovery:** after a valid result, try a corrupt PNG, a non-image, and a file larger than 20 MiB. The previous result must disappear. Clear the image and confirm the next analysis starts clean. Browser and operating-system file choosers may prefilter unsupported extensions.
- **Local handling:** file validation checks format, dimensions and decodability. It cannot confirm clinical gradability. App state is per browser session. Clear removes the displayed results and prepared input, not an immediate disk wipe. A private temporary cache is cleaned periodically (every 60 seconds, for files older than 900 seconds) and on a normal exit. Check Windows shutdown/cleanup locally.

## Implementation and scope

`app.py` wires the upload and run controls to Gradio and runs the upload check after preparation. `fundus_gate.py` holds the check and `gate_build.py` builds and reports it. `_baseline/prototype_core_v1.py` is the unchanged frozen adapter. `evidence.py` uses the label map, pair scores and geometry from the same GAT request to draw a second view of each sign. It traces transitions between adjacent labels on a copy of the input. The original renderer places the selected links and rank labels on top. No second segmentation or inference is needed. The displayed backend time is the original preparation, model and rendering metric. It excludes the optional display copies and browser rendering. The separate retinal-field control masks a copy of the Attention Rollout overlay. `views.py`, `interface.js` and `design.css` implement the UI. All display switches operate in the browser. Neither checkpoint nor private uploads are included. Serving is loopback only.

See `VALIDATION.md` for the checks that were run and the ones made on the Windows laptop. Browser timing: `experiments/browser_timing/README.md`.
