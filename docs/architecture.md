# Horizon Five architecture

[Overview](../README.md) · [Reproduction guide](reproduce.md) · [Research protocol](research-protocol.md)

Horizon Five separates the code that **generates evidence** from the app that **displays evidence**. The research package fits models offline. The dashboard reads seven reviewed JSON files. A visitor can change a chart, reveal a simulated outcome or introduce a temporary data fault without fitting a model or modifying a study.

## What reaches the dashboard?

```mermaid
flowchart TD
    A["Synthetic markets"] --> B["Two-stock replay"]
    A --> C["Locked simulation"]
    A --> D["Twelve-stock studies"]
    B --> E["Replay, explanations and quality"]
    B --> F["Development scores"]
    C --> G["Locked summary"]
    D --> H["Selection and calibration scores"]
    E --> J["Verify file digests"]
    F --> J
    G --> J
    H --> J
    J -->|Match| K["Streamlit workspace"]
    J -->|Mismatch| L["Withhold affected view"]
    classDef study fill:#132e46,stroke:#456481,color:#fff
    classDef file fill:#e8f7f4,stroke:#128474,color:#0c524d
    classDef hold fill:#f2edff,stroke:#8172da,color:#473793
    class A,B,C,D study
    class E,F,G,H,K file
    class L hold
```

The arrows describe the origin of the published records. Publishing is a separate review step. Running the app or a local experiment does not refresh the files. Each workspace checks its own inputs. The app can verify that the locked summary matches its expected digest. Only the original run holder can reconcile it with the local receipt.

| Dashboard input | Where it comes from | What the visitor can inspect |
| --- | --- | --- |
| [Replay](forecast-replay.json) and [explanations](forecast-explanations.json) | Four chronological logistic fits on ALPHA and BETA | Probabilities, later closes, training cutoffs and the contribution of each feature to log odds |
| [Quality panel](quality-panel.json) | The synthetic development bars and benchmark | How a missing close, duplicate or invalid bar changes the audit on a temporary copy |
| [Development](research-development.json) and [locked](research-locked.json) summaries | Two different paths and training schedules | Calibration, confidence, coverage and benchmark performance |
| [Selection](selection-by-seed.json) and [recalibration](recalibration-by-seed.json) records | Separate 20-seed studies | How a method fares on matched simulations, including losses and ties |

The [entry point](../streamlit_app.py) keeps visitor controls in Streamlit session state. The [demo check](../examples/check_demo.py) stages an explicit list of 24 files and exercises two sessions. The full research package, the original run folders and provider credentials are unnecessary for the public demo.

## How one forecast is scored

In the [expanded simulation](expansion-clock.md), the schedule determines which stock-session pairs need a decision. The code records the probability before looking up the fifth close. Missing data can prevent a forecast or prevent scoring an existing forecast. These outcomes have different meanings.

```mermaid
flowchart TD
    A["Stock and session"] --> B("Inputs ready by cutoff?")
    B -->|No| C["Record abstention"]
    B -->|Yes| D["Trailing features"]
    E["Earlier model fit"] --> F["Predict and save"]
    D --> F
    F --> G("Fifth close eligible?")
    G -->|No| H["Keep unscored"]
    G -->|Yes| I["Attach label and score"]
    classDef source fill:#132e46,stroke:#456481,color:#fff
    classDef ready fill:#e8f7f4,stroke:#128474,color:#0c524d
    classDef hold fill:#f2edff,stroke:#8172da,color:#473793
    class A,E source
    class D,F,I ready
    class C,H hold
```

A failed write stops evaluation before grading. A failed model receives its own status. The [decision ledger](../src/horizon_five/expansion/ledger.py) keeps the original keys for coverage checks. In the earlier two-stock workflow, keep the eligibility audit alongside the evaluation table because the feature matrix only contains eligible keys.

### Worked example from the two-stock replay

![ALPHA forecast on 23 August with the later five closes revealed and the original decision and training dates visible](figures/prediction-replay.png)

For this fictional ALPHA forecast, the last training label was available on **18 July**. The model used a 60-session stock window ending on **23 August**. Its 79.6% estimate applied to a modeled decision at **08:30 IST on 24 August**. The fifth scheduled close on **30 August** was 2.11% above the reference close.

The decision came after the reference close. A simulated entry at the next open would have a different starting price. The [export contract](inference.md) keeps the signal date, decision time, earliest entry and actual generation timestamp separate.

## Where the time boundaries fall

The studies use two clocks. The two-stock examples map synthetic observations to a 2023 exchange calendar. The longer experiments use 2,500 simulated session positions. Their dates do not represent real NSE sessions.

The table shows the first outer fold in the [recalibration study](recalibration.md). The positions are inclusive and start at zero. All 12 stocks have the same role on a given date.

| Block | Positions | Last usable signal → endpoint | Last five signal positions |
| --- | --- | --- | --- |
| Fit | 59–1,299 | 1,294 → 1,299 | 1,295–1,299 cannot train the model |
| Calibrate | 1,300–1,499 | 1,494 → 1,499 | 1,495–1,499 cannot fit the sigmoid |
| Evaluate | 1,500–1,699 | 1,694 → 1,699 | 1,695–1,699 receive forecasts but no scores |

For example, the outcome for signal 1,295 needs close 1,300. Using it for training would expose the first session of the calibration period. The historical bars remain available for later trailing features. In a complete evaluation block, 200 dates produce 2,400 forecasts and 195 dates produce 2,340 scores.

The [nested selection study](nested-selection.md) uses two inner validation windows inside the fitting period. It leaves calibration labels unused. The [locked evaluation](locked-evaluation.md) has its own earlier specification and uses raw logistic probabilities. Later experiments cannot change that result.

## Implementation map

| Responsibility | Implementation | Check to read |
| --- | --- | --- |
| Validate observations and schedule | [Daily bar interface](../src/horizon_five/data/providers.py), [validation](../src/horizon_five/data/validation.py) | [Missing and inconsistent rows](../tests/test_validation.py) |
| Build inputs and outcomes separately | [Features](../src/horizon_five/features.py), [targets](../src/horizon_five/targets.py), [walk-forward splits](../src/horizon_five/walk_forward.py) | [Feature causality](../tests/test_features.py), [purging](../tests/test_walk_forward.py) |
| Evaluate paired predictions | [Metrics](../src/horizon_five/evaluation.py), [uncertainty](../src/horizon_five/uncertainty.py), [locked run](../src/horizon_five/locked.py) | [Uncertainty tests](../tests/test_uncertainty.py), [receipt checks](../tests/test_locked.py) |
| Scale the synthetic experiments | [Feature matrix](../src/horizon_five/expansion/matrix.py), [selection](../src/horizon_five/expansion/selection.py), [recalibration](../src/horizon_five/expansion/recalibration.py) | [Wrong-market and shifted-input tests](../tests/test_study_integrity.py) |
| Restore development models and export | [Numeric bundles](../src/horizon_five/persistence.py), [inference](../src/horizon_five/inference.py), [handoff](../src/horizon_five/handoff.py) | [Model replay](../tests/test_inference.py), [CSV and Parquet round trip](../tests/test_handoff.py) |
| Serve reviewed results | [Dashboard](../streamlit_app.py), [release check](../examples/check_release.py) | [Session isolation](../tests/test_public_demo.py), [staged files](../tests/test_release.py) |

## Why the private pilot stops at validation

The [sync process](../src/horizon_five/data/sync.py) reconciles daily equity bars with a separate benchmark. The [catalog](catalog.md) records versions in SQLite. [Immutable Parquet files](parquet.md) preserve the observations. A [snapshot](snapshots.md) ties the two histories to a query window and a manifest so a correction can be replayed.

The [private pilot](market-review.md) has unresolved daily units, corporate actions, dated identities, benchmark conventions and availability times. A fixed present-day universe also introduces survivorship bias. The project requires evidence for the intended use of the data before training or publication. Neither the public dashboard nor the reported model comparisons read the private archive.
