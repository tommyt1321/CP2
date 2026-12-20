# Browser timing of Retina Insight

`cp2_ui_timer.py` measures how long Retina Insight takes from handing a photograph to the upload control until the grade and the five percentages are on screen. It starts the normal app with a small timing panel added to the page. The panel drives the real upload and Analyse controls, so the measured path is the same one a person uses.

Version 2 (20 Dec 2026) reads the final app's result label ("analysed in … s") and includes `fundus_gate.py` in the interface hash. The first version was used for the 26 Nov 2026 measurement, before the upload check existed.

## Run on Windows (Git Bash)

1. Stop any running Retina Insight server with Ctrl+C. Then run, from the project root:

   ```bash
   cd /c/CP2 && source .venv/Scripts/activate && python experiments/browser_timing/cp2_ui_timer.py
   ```

2. Open `http://127.0.0.1:7861` in one maximised Chrome or Edge tab and keep it in front. Use the same original photograph as the earlier run (`IDRiD_061.jpg` from the IDRiD grading test set, the full-size JPEG, not a screenshot).
3. In the timing panel, choose that file and press **Run 1 cold + 5 warm**. Do not touch the page until the six runs finish.
4. Press **Save timing CSV** and keep the file as the record. For another cold run, stop the server and start the timer again. Refreshing the page is not enough.

## What the columns mean

| Column | Interval |
|---|---|
| `upload_to_ready_ms` | From handing the chosen file to the upload control until "Image ready", with Analyse enabled. It includes the upload check. |
| `ready_to_auto_click_ms` | From ready to the automatic Analyse click. No waiting for a person. |
| `analyse_to_visible_ms` | From the Analyse click until the grade and the five percentages are visible. |
| `file_to_visible_ms` | The whole interval. The three intervals above add up to it. |
| `result_dom_to_visible_ms` | Part of the last interval: from the finished result markup to the visibility check. |
| `backend_s_displayed` | The app's own "analysed in" value for the same result. It covers preparation, the model and drawing the maps on the server. It overlaps the browser intervals and does not include the upload check. |

Every run uses the same file and the app's own handlers. The clock is `performance.now()`. Choosing the file, starting the app and clearing between runs are outside the intervals. The page waits for two animation frames and checks that the grade and the percentages are in view, so the end point is when the browser can paint the result, not when a person reads it. A hidden tab, a changed window size, a failed step or a timeout stops the series without a CSV.

## Reporting

Report the first run as process-cold (the model is already loaded) and the median and range of the five warm runs, with the file, the computer, the browser and this protocol. The numbers describe repeated use of one photograph on one computer. They are not a benchmark across images.

## Check of this version

On 20 Dec 2026 the script was run against the final app with an untrained stand-in model on a CPU in headless Chrome. All six runs completed and the CSV was written with every column filled. Those fixture times are not results.
