# Horizon Five · Public demo checks

The demo explains historical forecasts for fictional stocks. One replay can illustrate how a model works. For evidence on its performance, open **Research** and read the locked result first. The locked logistic model had **higher** log loss than historical frequency by 0.232141. The separate development result favored logistic by 0.069411. Neither result estimates performance on Indian equities.

## Choose one environment

Use Python 3.13 from the repository root. A research installation already contains the dashboard dependencies. Keep it for development.

| Purpose | Installation in a fresh virtual environment | Check |
| --- | --- | --- |
| Demo only | `python -m pip install -r requirements.txt` | `python -I examples/check_demo.py --minimal` |
| Research and tests | `python -m pip install -e ".[dev]"` | `python examples/check_demo.py` |

Run `python -m pip check` after installation. Launch either environment with `python -m streamlit run streamlit_app.py`. The four pinned demo packages have additional dependencies. The demo pins cover the direct packages only. The research wheel and the source checkout keep their existing training dependencies.

The demo entry point uses the installed package when available. In a demo-only checkout it imports the local `src` tree. The minimal check deliberately fails if it detects an installed Horizon Five package, scikit-learn, QuantLens or XGBoost. Run the standard check in your normal development environment.

## What the check verifies

The checker creates a temporary folder from an explicit list of files, loads the five workspaces with Streamlit AppTest and checks two independent sessions. It checks the recorded results, switches between studies, introduces a missing close in memory and resets the first session. The second visitor must still see their original BETA outcome. It checks the imported project modules and compares the staged files with the originals after the exercise.

The reported seconds measure local AppTest runs. The first render excludes installation and Streamlit startup. The interaction time covers multiple reruns. These measurements do not predict hosted latency or how many simultaneous users a host can serve. AppTest can log a `missing ScriptRunContext` warning when started from the command line. The command must still exit successfully and print the final seven-file check.

| Workspace | Reviewed data | Expected check |
| --- | --- | --- |
| Prediction replay | `forecast-replay.json` | ALPHA on 23 August 2023 starts at 79.6% with the outcome hidden. |
| Explain forecast | Replay and `forecast-explanations.json` | At the training mean for centered RSI, the estimate changes to 89.5% with other inputs fixed. |
| Forecast comparison | `selection-by-seed.json` and `recalibration-by-seed.json` | Weak-signal log loss changes by +0.000150 and +0.001507. Both registered intervals include zero. |
| Research | `research-locked.json`, `research-development.json` and replay | Opening the locked summary reads an existing result. It never runs another evaluation. |
| Data quality | `quality-panel.json`, replay and development summary | A missing fifth close leaves the outcome unknown. The saved files stay unchanged. |

The release readers verify the expected digests. A missing or changed input makes the affected view unavailable. Restore the reviewed files from the same commit before continuing. Reset only clears the visitor's controls. It cannot repair files.

## Browser check before publishing

1. Open the app in two independent browser sessions. In the first choose BETA and reveal the outcome.
2. In the second, choose **Data quality** and **Duplicate replaces a bar**. Expect 328 equity rows and 327 distinct stock-dates. Download the synthetic audit and verify the same counts.
3. Press **Reset** in the second session. Confirm ALPHA, 23 August 2023, 60 chart sessions and a hidden outcome. BETA should remain revealed in the first session.
4. Check the five navigation choices at phone and desktop widths. Use Tab to reach the workspace control, the arrow keys to move focus, and Enter or Space to select. Focus a comparison bar to read its seed and signed difference. Full records are available below the chart.

## Release boundary

Use a clean checkout with the root `streamlit_app.py`, `requirements.txt` and `.streamlit/config.toml`. The temporary folder checks the minimum public file set. It does not change what a hosting service can read from a repository. Review the staged diff and run `python examples/check_data_boundary.py` before pushing. Do not include provider credentials, personal files, private archives or local run directories. The browser uses generic exception messages. Keep server logs private.

The dedicated CI job checks a demo-only installation. The editable and wheel jobs continue to test the research package. After deploying, repeat the browser check against the hosted URL before sharing it. This phase does not publish the application or authorize live forecasts.
