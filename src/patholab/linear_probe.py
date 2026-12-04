"""Linear probe: logistic regression on frozen features.

Usage (after patholab.features has been run with the same config):
    uv run python -m patholab.linear_probe --config configs/probe_phikon.yaml

The regularisation strength C is chosen on the validation split; the test split
is evaluated once with the chosen model. Outputs go to outputs/<run_name>/ in the
same format as patholab.train, so the Streamlit viewer can show them too, plus the
fitted model itself (probe.joblib), which the Stage 5 heatmap applies to slide tiles.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from patholab.evaluate import plot_confusion_matrix
from patholab.features import features_path, load_features
from patholab.metrics import compute_metrics, save_predictions


def probe_path(run_dir: Path) -> Path:
    return Path(run_dir) / "probe.joblib"


def fit_probe(x, y, c: float, pcfg: dict[str, Any], seed: int) -> Pipeline:
    # Standardising features puts all dimensions on one scale, so a single C makes sense.
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, max_iter=pcfg["max_iter"], random_state=seed),
    ).fit(x, y)


def run(cfg: dict[str, Any], out_root: Path = Path("outputs")) -> dict[str, Any]:
    pcfg, threshold = cfg["probe"], cfg["eval"]["threshold"]
    x_tr, y_tr, _ = load_features(features_path(cfg, "train"))
    x_va, y_va, _ = load_features(features_path(cfg, "valid"))
    x_te, y_te, idx_te = load_features(features_path(cfg, "test"))
    print(f"features: dim {x_tr.shape[1]}, train {len(y_tr):,}, valid {len(y_va):,}")

    search, best = [], None
    for c in pcfg["C_grid"]:
        model = fit_probe(x_tr, y_tr, c, pcfg, cfg["seed"])
        valid = compute_metrics(y_va, model.predict_proba(x_va)[:, 1], threshold)
        search.append({"C": c, **valid})
        print(f"  C={c:<8g} valid AUC {valid['auc']:.4f}  acc {valid['accuracy']:.4f}")
        if best is None or valid["auc"] > best[1]:
            best = (c, valid["auc"], model)

    best_c, _, model = best
    p_te = model.predict_proba(x_te)[:, 1]
    test = compute_metrics(y_te, p_te, threshold)
    print(f"best C={best_c:g}  TEST AUC {test['auc']:.4f}  acc {test['accuracy']:.4f}")

    out_dir = out_root / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    metrics = {"run_name": cfg["run_name"], "best_C": best_c, "search": search, "test": test}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    save_predictions(out_dir, "test", idx_te, y_te, p_te)
    joblib.dump(model, probe_path(out_dir))
    plot_confusion_matrix(
        test["confusion_matrix"], out_dir / "confusion_matrix.png", f"{cfg['run_name']} — test"
    )
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Logistic regression on frozen features.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    with args.config.open() as f:
        run(yaml.safe_load(f))


if __name__ == "__main__":
    main()
