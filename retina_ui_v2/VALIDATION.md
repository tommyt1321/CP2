# Engineering acceptance · Retina Insight Gradio v2

The delivered UI ran in Chromium against the real Gradio 6.31.0 service, using the real preparation, Attention Rollout and GAT code. The engineering backend used an **untrained CPU A3** with the public original IDRiD segmentation/testing/IDRiD_61. Its scores are not project results and are deliberately excluded. The production launcher only accepts the previously verified A3 epoch-21 checkpoint and project environment.

| Check | Observed result |
| --- | --- |
| Responsive type and containers | At 320, 390, 768, 820, 1068, 1121, 1280 and 1440 CSS pixels, five screen states passed the checks for wrapping and clipping. Tests measured the visible text ranges inside controls, the longest DR label, percentage and table cells, page width, desktop card sizes, shared gutters, and fixed header/footer. |
| Navigation | Overview, Regional relevance and Region relationships switched correctly. Keyboard tab-list navigation, the About dialog, automatic result focus on a narrow screen and return to Full canvas worked. |
| Real input and browser output wiring | A valid original went through upload and preparation; its model-input panel was pixel-identical to the accepted 384 × 384 reference. The engineering run returned five probabilities and two signed overlays with matching ranked tables. No engineering predictions or images are bundled. |
| Display-only retinal field | All **81,767** pixels inside the estimate matched the full overlay; all **65,689** exterior pixels were black. The original input remained unchanged. Across all three tabs and both field transitions, the analysis callback ran **once** (that one computation performs the underlying model forwards). |
| Input replacement and recovery | Unsupported extension, a file over 20 MiB and corrupt data cleared prior result panels and disabled analysis. A long valid filename remained readable. Clear removed the input and result. An intentionally failed analysis left no stale prediction and permitted retry. |
| Missing evidence | A missing, invalid or mismatched footprint yields no masked copy. The full map remains available with an explanation. Empty signed lists remain empty. |
| Frozen adapter | The packaged `_baseline/prototype_core_v1.py` matches the existing v1 source byte-for-byte (SHA-256 `44acfc098fe969b073ee74502b63b001b1a595e3bb81e58288ccc2bd56df1433`). |

### Result display revision

In Gradio 6.31.0, a dark theme reproduced the pale `#F4F4F5` text visible in the Windows screenshots despite the white result cards. At the same scroll offset the previous result tabs were behind the fixed header. The updated presentation was checked in Chromium with Gradio set to light, set to dark, and following a dark system preference, at viewport widths of 320, 390, 768, 820, 951, 1068, 1280 and 1440 CSS pixels.

- The brand, class labels and percentages on white measured 13.03:1 contrast (previously 1.10:1 with the dark theme); the grade description on its tinted card measured 11.85:1. The signed table values, captions, footer, primary upload button and dialog text were also checked on their rendered backgrounds.
- The three tabs had equal widths and remained clickable directly below the header on scroll. Mouse and keyboard tab changes exposed the new panel heading. Compact tab names, grade labels and percentages fitted without horizontal scrolling. In the desktop two-column layout the grade and probability cards matched in size, and the two relationship images and table tops aligned.
- These checks used the production Gradio components and a private layout fixture. They did not run inference or evaluate a new prediction. The fixture is not distributed.

### Action feedback, display controls and modal

The two display controls previously differed by two CSS pixels in vertical position in Chromium. Both now have the same top, width and height in either selected state. The native About dialog is centred relative to the viewport rather than the page; it remained centred after scrolling at 1177 × 881, 390 × 844, 320 × 568 and 820 × 420. Short viewports allow the dialog content to scroll.

The production Gradio callbacks and browser UI were exercised with an untrained engineering A3 and deliberately slowed preparation and inference. The centred ring appeared on activation, remained through intermediate preparation and analysis messages, and cleared when the new result, ready, error or cleared state was presented. Repeated invalid input received a new completion marker even when the error text was identical. Tests covered both sample buttons, native file chooser cancellation, valid and corrupt uploads, failed inference, duplicate attempts while busy, the sample selector, mouse and keyboard navigation, and opening and dismissing the dialog. Local display and navigation controls did not trigger additional inference. Reduced motion kept the activity indicator static. An injected upload failure and a queue submission failure both released the overlay and offered reload. The test harness and its outputs are not included.

This browser QA does not establish diagnostic accuracy, clinical usability, or Windows/CUDA parity. The final version was checked in the browser on the Windows laptop on 23 December 2026.

### SLIC boundaries in the relationship panels

The optional outlines use the GAT label map from the same analysis. For IDRiD_61, the independently reconstructed canonical input and 256-region partition were used with the ten pairs and rounded scores transcribed from the submitted Windows result. This checked drawing geometry, not a new checkpoint prediction. Before the links were drawn, only pixels at transitions between labels changed in the display copy. The original RGB, labels, pair data and original signed images remained unchanged; solid link, node and shared-border colours were preserved at the same rendered pixels. A 255-region test grid was accepted with its actual count. An incompatible grid disabled the optional display and left the original output available.

In the Gradio 6.31.0 browser test, one analysis with the untrained engineering backend was followed by toggling both signed panels, navigating away and back, changing the separate retinal-field setting and toggling back with the keyboard. Both ranked tables, the overview and the original signed image sources matched their initial values. There was no second analysis or browser POST from these display actions. The control fit at 1440, 390 and 320 CSS pixels. Clearing the workspace removed the switch and its maps.

### Upload check for images that do not look like fundus photographs

`fundus_gate.py`, `gate_build.py` and the change in `app.py` were tested on a CPU fixture with an untrained A3 stand-in and designed images (24 training, 20 validation, 8 test and 6 IDRiD-like fundus images; landscapes and document images as non-fundus inputs). The fixture scores are not project results. All 43 checks passed:

- The feature path gives the same logits as the app's analysis path and a direct forward pass (maximum difference 0.0), and the same normalised CLS vector.
- The 2nd-nearest distance and the threshold (smallest score keeping at least 95% of the validation images; the 501st of 527) equal independent recomputations; the score table and kept counts match them.
- The bank holds training features only. A rebuild reuses saved parts and gives the same bank hash and threshold. A completed build is not replaced.
- Refused with a message: reference logits off by more than 5e-4, a changed label, a missing reference image, a changed image hash, overlapping splits, a wrong set size; on loading, a missing build (with the build instruction), another checkpoint, a changed bank, a changed `fundus_gate.py`, a changed threshold, an incomplete build and another k.
- Non-fundus folder: each file gets one outcome; GIF, text and EXIF-rotated files stop at the existing file checks; the bank and threshold do not change; the table holds no paths.
- App: an image below the threshold is ready to analyse and the analysis still completes; an image above it shows "Image not accepted" with the explanation and no grade name; the startup record carries the threshold and bank hash; the frozen model is unchanged after all tests.

Laptop GPU build, 20 Dec 2026 (72 min): threshold 0.15175 (501 of 527 validation images kept). Test and IDRiD logits agreed with the saved A3 evaluation tables (maximum difference 3.8e-6 and 2.9e-6, no changed prediction). Kept: APTOS test 492 of 524 (93.9%), IDRiD primary 459 of 502 (91.4%); both app samples kept. Non-fundus folder (37 openly licensed images, `environment/nonfundus_test_sources.csv`): 37 of 37 not graded; the lowest score was 0.158. In the browser, a landscape and a dark, blurred fundus photograph were not graded. Known limitation: a contact sheet of 40 synthetic fundus images scored 0.143 and was graded, because a picture made of fundus images looks fundus-like to the model; About says so. Full record: project notes `CP2_nonfundus_gate_results_2026-12-20`.

### Plain-language wording (20 Dec 2026)

After the developer's heuristic review (items R1, D1, D2, X1, X2), every visible sentence was rewritten in plain English: the start screen, input notes, sample note, status and error messages, the three result tabs, the About dialog, the footer and the browser messages. Technical terms such as logit, gate, softmax, canvas, class-agnostic, SLIC, superpixel, sensitivity and backend no longer appear in the visible text; method names stay as small labels (Attention Rollout, Graph attention) and are explained in About. The tabs are now Grade, Regional relevance and Region relationships; the map buttons are Whole image and Retina only; the outline switch is Show region outlines. Regional relevance now shows a colour scale (Least to Most) under the map. The start screen and the footer say that the result is not a medical diagnosis. The input messages of the frozen adapter are shown in plain versions by `app.py`; `_baseline/prototype_core_v1.py` is unchanged.

Checked on the CPU fixture (6 more checks; 49 in total, all passed): every replaced adapter message exists in the adapter and every adapter message has a plain version; no listed technical term appears in the visible text of a result, the About dialog or the start screen; the colour scale is present; the start screen and footer carry the diagnosis note; the plain input messages contain none of the terms. Screenshots at 1280 × 900 and 390 × 844 in headless Chrome (start, ready, the three tabs, About, an image that is not graded) showed no clipped or overlapping text after the footer's second label was hidden on narrow screens.

### Grade meanings, map strength, larger view and linked tables (20 Dec 2026)

Added after the heuristic review (X1, X2, X4) and the wording pass: the Grade tab gives a plain description of the predicted grade from the international definitions of the International Clinical Diabetic Retinopathy scale (Wilkinson et al., 2003, Ophthalmology 110(9), 1677-1682), with a note that the model does not check these signs one by one. Regional relevance stacks the relevance map on the photograph with a Map strength control (100% equals the earlier overlay; lower values let the photograph show through), and Retina only masks the photograph and the map in the same way. Each map has a View larger button. Each row of the two link tables highlights its link on the map when pointed at or focused, and a click or Enter keeps it highlighted. Visible sentences no longer use semicolons, colons or dashes.

Checked on the CPU fixture (54 checks, all passed; 5 new): no semicolon, colon or dash in the visible sentences and messages; the description of the predicted grade is shown; the map is stacked with a strength control; one highlight per linked row; each highlight end point lands on the drawn link dot of the same rank in the rendered relationship image. In headless Chrome: Map strength 30% gave opacity 0.3 in the page and in the larger view; Esc closed the larger view and returned focus to its button; hovering a row showed its highlight and leaving hid it; a click kept it and a second click cleared it; the highlight sat on the matching link. No clipped text at 1280 and 390 pixels.


Spacing fix (20 Dec 2026): in Region relationships the View larger button sat directly on the link table. The table block now has 14 px of space above it. Checked on the CPU fixture (54 checks passed) and in screenshots at 1280 and 390 px wide.
