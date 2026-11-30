# Radiosonde-informed correction of ERA5 integrated water vapour

This workflow estimates radiosonde-minus-ERA5 integrated water vapour (IWV) bias using separate warm- and cold-season CatBoost models. The corrected product adds the predicted bias to ERA5 IWV. The code covers feature construction, physical station and launch-epoch deduplication, training, validation, and station and grid inference.

## Quick start

Run from the repository root with Python 3.11 or later. The example creates temporary input tables and model artifacts.

```sh
python -m pip install catboost joblib numpy openpyxl pandas scikit-learn
python -B examples/synthetic_inference.py
```

The check runs the same batch inference command used for study feature tables. It checks height eligibility and corrected IWV arithmetic on synthetic CSV and Excel inputs.

## Seasonal training and batch inference

Install the research dependencies with `python -m pip install -r requirements.txt`. Set `ERA5_IWV_ROOT` to the study data directory with `igra2_europe_2021_2025.xlsx` and `rs_list.xlsx`. Supply processed IGRA and University of Wyoming station workbooks named `TRAIN_dataset_*.xlsx`.

```sh
python code/model/47_station_heldout_training.py train --season summer --igra-dir path/to/igra --uow-dir path/to/uow --model-root path/to/models
python code/model/47_station_heldout_training.py infer --season summer --model-root path/to/models path/to/features path/to/results
```

Training writes the seasonal CatBoost model, scaler, metadata and evaluation tables. Inference reads CSV or Excel tables with the `FEATURES` columns in the [model script](code/model/47_station_heldout_training.py), and writes outputs to a separate directory. Rows above the model height limit receive an eligibility flag and blank predictions. Use model and scaler files from a trusted source.

## Study data and archived analyses

See [data sources](DATA_SOURCES.md) for provider links. The study scripts under `code/preprocessing`, `code/validation`, `code/gnss` and `code/grid` consume the original manifests, collocations, processed tables, model configurations or local helper modules. Use their CLI help when available and follow the file inputs declared in each script. Set `ERA5_IWV_PAIR_PIPELINE` for the station-pair audits and `ERA5_IWV_MATLAB_HELPERS` for MATLAB preprocessing. GNSS download and DEM retrieval scripts contact their respective providers.

## Evaluation

The station holdout, grouped cross-validation and independent temporal test evaluate performance against radiosondes. External GNSS comparisons use a separate collocation and evaluation workflow in `code/gnss`. The paper reports the two evaluations separately. In the study inventory, `source::station` identifies each physical station after the cross-provider station audit. Review this key before reusing the workflow on a different station inventory.

## Citation

Wang, L., & Kutterer, H. Radiosonde-informed machine learning correction of ERA5 integrated water vapor: spatiotemporal generalization and external GNSS evaluation. *Atmospheric Research*, 345, 109379. Online October 2026, February 2027 issue. [Article](https://doi.org/10.1016/j.atmosres.2026.109379) · [Open-access full text at KIT](https://publikationen.bibliothek.kit.edu/en/1000198087)

The unchanged [article PDF](paper/wang-kutterer-era5-atmospheric-research.pdf) by Lingke Wang and Hansjörg Kutterer is redistributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Publisher record](https://doi.org/10.1016/j.atmosres.2026.109379)

## Archive and licence

The research scripts are adapted from the [Zenodo v1.0.0 archive](https://doi.org/10.5281/zenodo.22936890) by Lingke Wang and Hansjörg Kutterer under [CC BY 4.0](LICENSE.txt). This GitHub edition replaces machine-specific paths with configurable paths and adds documentation and a synthetic inference check. It preserves the underlying model and evaluation logic. The DOI points to the original archive.
