"""Exercise the research inference entry point using synthetic data."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.preprocessing import StandardScaler

SCRIPT = Path(__file__).resolve().parents[1] / "code/model/47_station_heldout_training.py"


def main():
    spec = spec_from_file_location("station_model", SCRIPT)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(5)
    data = pd.DataFrame(rng.normal(size=(20, len(module.FEATURES))), columns=module.FEATURES)
    data["Flag"] = np.arange(len(data)) % 2
    data["month"] = 7
    data["height"] = np.arange(len(data)) * 20.0
    data["era5_iwv"] += 20.0
    data["vmf3_iwv"] += 20.0
    scaler = StandardScaler().fit(data[module.NUM])
    predictors = data.copy()
    predictors[module.NUM] = scaler.transform(data[module.NUM])
    model = CatBoostRegressor(iterations=5, depth=2, random_seed=5, verbose=False, allow_writing_files=False)
    model.fit(predictors, np.arange(len(data)) / 10, cat_features=module.CAT)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        model_dir = root / "models" / "summer"
        model_dir.mkdir(parents=True)
        model.save_model(model_dir / "catboost_summer.cbm")
        joblib.dump(scaler, model_dir / "scaler_summer.joblib")
        (model_dir / "metadata_summer.json").write_text(
            json.dumps({"height_max_m": 300, "y_std": 1, "y_mean": 0}), encoding="utf-8"
        )
        input_dir = root / "inputs"
        input_dir.mkdir()
        data.to_csv(input_dir / "synthetic.csv", index=False)
        above_limit = data.loc[data.height > 300]
        above_limit.to_excel(input_dir / "above_limit.xlsx", index=False)
        output_dir = root / "outputs"
        subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "infer", "--season", "summer",
             "--model-root", str(root / "models"), str(input_dir), str(output_dir)],
            check=True,
        )
        result = pd.read_csv(output_dir / "synthetic.csv")
        eligible = data.height <= 300
        assert result.model_height_eligible.equals(eligible)
        assert result.loc[~eligible, "corrected_iwv"].isna().all()
        np.testing.assert_allclose(
            result.loc[eligible, "corrected_iwv"],
            result.loc[eligible, "era5_iwv"] + result.loc[eligible, "pred_bias"],
        )
        rejected = pd.read_excel(output_dir / "above_limit.xlsx")
        assert len(rejected) == len(above_limit)
        assert not rejected.model_height_eligible.any()
        assert rejected[["pred_bias", "corrected_iwv"]].isna().all().all()
    print("Synthetic inference passed for mixed-height CSV and above-limit Excel inputs.")


if __name__ == "__main__":
    main()
