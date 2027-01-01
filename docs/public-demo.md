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

## Release check before pushing

Stage only the files intended for the commit. In the research environment run these commands from the root.

```powershell
python examples/check_release.py
python examples/check_demo.py
git diff --cached --check
git diff --cached --stat
git diff --cached
```

Review the diff on your machine. Never post the contents of a suspected secret.

| Check | What it verifies | What to do on failure |
| --- | --- | --- |
| Repository rules | The staged root `.gitignore` matches the local copy apart from CRLF. Ten probes and the reserved path check pass. | Inspect the staged rules and any accidentally added files. |
| Staged content | Git searches the index for selected private key headers, JWT-like strings, GitHub tokens, bearer credentials and long literal key assignments. | Stop before pushing. Inspect locally and remove sensitive content from the proposed commit. If exposed, revoke or rotate it. |
| Public inputs | All 24 files listed by `examples/check_demo.py` are ordinary tracked files. Their staged bytes match the local files after normalizing CRLF. | Review differences before staging. A local fix alone leaves the previous version in the index. |
| Demo configuration | Four direct packages have exact version pins. Error details, usage collection and static file serving are disabled in project configuration. | Review any deliberate change to dependencies and settings with the corresponding tests. |
| Runtime | The separate demo check stages only the public files, exercises every workspace, and verifies two independent sessions. | Repair missing or altered evidence from the same reviewed revision. |

The staged scan uses Git locally. It reports no matched content or filenames. It can miss unfamiliar tokens, short credentials, compressed material or personal information. It can also flag invented examples. The release check does not scan history or prove that the host will enforce the project settings. The pin check covers the four direct requirements. It does not audit all transitive dependencies.

CI repeats the release check in the public demo job before installing dashboard dependencies. A push already sends the commit to the remote. Run the local check first.

## Release boundary

Use a clean checkout with the root `streamlit_app.py`, `requirements.txt` and `.streamlit/config.toml`. The 24-file temporary copy is a test fixture. A host connected to the full repository can still access other tracked files. Keep credentials, private archives, personal files and local run directories out of the repository and deployment. Keep server logs private.

The editable and wheel jobs test the research package. The public demo job uses only the dashboard requirements. After deployment, repeat the browser check against the hosted URL before sharing it. The application remains a synthetic demonstration.
