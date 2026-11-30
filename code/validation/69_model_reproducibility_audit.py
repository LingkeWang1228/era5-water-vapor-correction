"""Minimal Reviewer 1 Comment 5 audit; no tuning and no model artifacts overwritten."""
from __future__ import annotations
import os

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

ROOT = Path(os.environ.get('ERA5_IWV_ROOT', '.'))
PIPE = Path(str(Path(__file__).resolve().parents[1] / 'model' / '47_station_heldout_training.py'))
MODEL_ROOT = ROOT / "final_station_heldout_models"
OUT = ROOT / "reviewer_revision" / "R1C5"


def load_pipeline():
    spec = importlib.util.spec_from_file_location("current_pipeline", PIPE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def deduplicate(frame):
    x = frame.copy()
    x["physical_station"] = x["station_group"].astype(str)
    return x.drop_duplicates(["physical_station", "epoch"], keep="first").copy()


def score(y, pred):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "R2": float(r2_score(y, pred)),
    }


def evaluate(season, p):
    limit = 15 if season == "winter" else 20
    train = deduplicate(p.load_data(
        ROOT / "Training_data2_recomputed_igra",
        ROOT / "Training_data2_fixed" / "uow", season, limit, "train"))
    test = deduplicate(p.load_data(
        ROOT / "Training_data2_recomputed_igra",
        ROOT / "Training_data2_fixed" / "uow", season, limit, "test"))
    expected = {"winter": (103076, 32493), "summer": (99672, 31858)}[season]
    if (len(train), len(test)) != expected:
        raise RuntimeError(f"{season}: rows {(len(train),len(test))}, expected {expected}")

    xtr, xte, _ = p.scaled(train, test)
    ytr = train.IWV_bias.astype(float)
    yte = test.IWV_bias.astype(float)
    ym, ys = float(ytr.mean()), float(ytr.std())
    yn = (ytr - ym) / ys
    weights = train["quality"].map({1: 1, 0: 1}) if "quality" in train else None

    models = {
        "Ridge": Ridge(alpha=1),
        "MLP": MLPRegressor(hidden_layer_sizes=(128, 64), activation="relu",
                            alpha=1e-3, max_iter=500, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=1500, max_depth=4,
                                learning_rate=0.03, subsample=0.7,
                                colsample_bytree=0.6, reg_alpha=1.0,
                                reg_lambda=5.0, min_child_weight=25,
                                gamma=0.1, n_jobs=-1, random_state=42),
    }
    rows = []
    for name, model in models.items():
        kwargs = {"sample_weight": weights} if weights is not None and name == "XGBoost" else {}
        model.fit(xtr, yn, **kwargs)
        pred = model.predict(xte) * ys + ym
        result = score(yte, pred)
        rows.append({"Season": season, "Model": name, "N": len(test), **result})
        print(f"{season} {name}: RMSE={result['RMSE']:.6f} R2={result['R2']:.6f}", flush=True)

    params = json.loads((MODEL_ROOT / season / "best_params.json").read_text())
    cat = CatBoostRegressor(**params, loss_function="RMSE", eval_metric="RMSE",
                            random_seed=42, verbose=0, allow_writing_files=False)
    cat.fit(xtr, yn, cat_features=p.CAT, sample_weight=weights)
    pred = cat.predict(xte) * ys + ym
    result = score(yte, pred)
    rows.append({"Season": season, "Model": "CatBoost", "N": len(test), **result})
    print(f"{season} CatBoost: RMSE={result['RMSE']:.6f} R2={result['R2']:.6f}", flush=True)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_pipeline()
    rows = evaluate("winter", p) + evaluate("summer", p)
    pd.DataFrame(rows).to_csv(OUT / "R1C5_model_comparison_internal.csv", index=False)
    print("MODEL COMPARISON COMPLETE", flush=True)


if __name__ == "__main__":
    main()
