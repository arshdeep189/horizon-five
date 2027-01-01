"""Replay the fixed logistic reference from synthetic bars, separate from report mode."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from horizon_five.data.controls import generate_control_market
from horizon_five.data.market import SyntheticMarket
from horizon_five.expansion.archive import create_archive
from horizon_five.expansion.clock import UNIVERSE, grid
from horizon_five.expansion.matrix import build_matrix
from horizon_five.expansion.panel import prepare_panel
from horizon_five.expansion.protocol import CLOCK
from horizon_five.expansion.scenarios import paired_markets

DOCS = Path(__file__).resolve().parents[1] / "docs"
# The original public development receipts. Never infer trust from the local archive.
RECEIPTS = {
    "paired-v1": "ecf3ab2c6088b118ccd3f10291669afadf2f938c8dbd2bf6b46a3a78f9d0b8db",
    "selection-v1": "978e426c2e93307be19461898b4165337400cc37b24e991441dbfa759b6a6699",
    "recalibration-v1": "09a93f41613a0107a0b94ed97eb2f38754ca40d0e9d826a1b0097dc3d61fa878",
}
FIRST_SEED = {"paired-v1": 160001, "selection-v1": 161001, "recalibration-v1": 162001}


def checked(path: Path, expected: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Receipt mismatch for {path.name}")
    return raw


def tables(
    root: Path, manifest: dict, seed: int, case: str, fold: int
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Decode only the two receipt-verified tables for this evaluation block."""
    key = f"{seed}/{case}/{fold}"
    if root.name == "paired-v1":
        hashes = next(row["files"] for row in manifest["records"] if row["seed"] == seed)
        names = [f"{seed}/{case}-{fold}-{role}.parquet" for role in ("forecasts", "outcomes")]
        folder, column = root, "logistic"
    else:
        folder, hashes = root / key, manifest["files"][key]
        if root.name == "selection-v1":
            names, column = ["outer.parquet", "outcomes.parquet"], "reference"
        else:
            names, column = ["evaluation_forecasts", "evaluation_outcomes"], "raw"
    frames = []
    for name in names:
        path = folder / (name if name.endswith(".parquet") else name + ".parquet")
        frame = pd.read_parquet(BytesIO(checked(path, hashes[name])), engine="pyarrow")
        frames.append(frame.set_index(["position", "symbol"]))
    return frames[0], frames[1], column


def verify_block(
    market: SyntheticMarket,
    x: pd.DataFrame,
    fold: int,
    pred: pd.DataFrame,
    outcomes: pd.DataFrame,
    column: str,
) -> float:
    """Use direct scheduled slices and separate scikit-learn calls for the fixed reference."""
    start = 1500 + (fold - 1) * 200
    stop = start + 200
    fit_stop = start - 200
    keys = grid(start, stop)
    if not pred.index.identical(keys) or not outcomes.index.identical(keys):
        raise ValueError("Unexpected evaluation keys")
    close = market.bars.close.unstack("symbol").to_numpy()
    labels = close[5:] > close[:-5]
    observed = labels[start : stop - 5].ravel()
    saved = outcomes.target
    if (
        saved.iloc[: len(observed)].isna().any()
        or not np.array_equal(saved.iloc[: len(observed)].to_numpy(), observed)
        or saved.iloc[len(observed) :].notna().any()
    ):
        raise ValueError("Saved targets disagree with the scheduled fifth closes")
    train = x.loc[grid(59, fit_stop - 5)]
    y = labels[59 : fit_stop - 5].ravel().astype(int)
    if (
        pred.frequency.isna().any()
        or not pred.frequency.eq((int(y.sum()) + 1) / (len(y) + 2)).all()
    ):
        raise ValueError("Frequency disagrees with mature training labels")
    if column == "logistic":
        volume = market.bars.volume.unstack("symbol")
        counts = (volume > 100_000).rolling(5).sum().iloc[start:stop]
        if not np.array_equal(pred.high_volume_count_5, counts.to_numpy().ravel()):
            raise ValueError("Saved volume counts disagree with native shares")
    scale = StandardScaler().fit(train)
    model = LogisticRegression(C=1, solver="lbfgs", tol=1e-8, max_iter=1000, random_state=42)
    model.fit(scale.transform(train), y)
    expected = model.predict_proba(scale.transform(x.loc[keys]))[:, 1]
    actual = pred[column].to_numpy(dtype=float)
    error = float(np.max(np.abs(expected - actual)))
    if (
        not np.isfinite(error)
        or error > 1e-10
        or not np.array_equal(actual >= 0.5, expected >= 0.5)
    ):
        raise ValueError(f"Fixed logistic reference mismatch in fold {fold}, max error {error}")
    return error


def audit(root: Path, receipt: str, seeds: range) -> None:
    manifest = json.loads(checked(root / "manifest.json", receipt))
    runs, worst = 0, 0.0
    for seed in seeds:
        if root.name == "paired-v1":
            paths = paired_markets(seed)
        else:
            paths = {
                case: generate_control_market(2500, seed=seed, effect=effect, universe=UNIVERSE)
                for case, effect in (("null", 0.0), ("weak", 0.0015), ("strong", 0.006))
            }
        for case, market in paths.items():
            x = build_matrix(prepare_panel(CLOCK, market)).values
            folds = 1 if case in ("disappearance", "reversal") else 5
            for fold in range(1, folds + 1):
                frames = tables(root, manifest, seed, case, fold)
                worst = max(worst, verify_block(market, x, fold, *frames))
                runs += 1
    print(
        f"PASS | {root.name} | Folds {runs} | Reference forecasts {runs * 2400} "
        f"| Scored {runs * 2340} | Max error {worst:.3g}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="Parent of all three original synthetic runs")
    args = parser.parse_args()
    if args.archives is None:
        print("REHEARSAL | Synthetic seed 42 | Temporary files only", flush=True)
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "paired-v1"
            receipt = create_archive(root, DOCS / "paired-protocol.json", study=False)
            audit(root, receipt, range(42, 43))
    else:
        print("REPRODUCTION | Refit development references in memory | No archive writes")
        for name, receipt in RECEIPTS.items():
            first = FIRST_SEED[name]
            audit(args.archives / name, receipt, range(first, first + 20))
    print("SYNTHETIC | No reserved evaluation, real data or model selection")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"STOP | Reference audit incomplete | {exc}") from exc
