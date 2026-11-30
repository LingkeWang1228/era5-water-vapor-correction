# Radiosonde-informed correction of ERA5 integrated water vapour

This workflow estimates radiosonde-minus-ERA5 integrated water vapour (IWV) bias using separate warm- and cold-season CatBoost models. The corrected product adds the predicted bias to ERA5 IWV. The code covers feature construction, physical station and launch-epoch deduplication, training, validation, and station and grid inference.

## Data and configuration

See [data sources](DATA_SOURCES.md). Obtain the radiosonde profiles, ERA5, VMF3, terrain and climate inputs and GNSS observations from their providers. Model artifacts and research data are supplied separately by the user. The core feature names and height eligibility rule are in `code/model/47_station_heldout_training.py`.

Set `ERA5_IWV_ROOT` to the external research data directory. Some scripts resolve manifests and caches relative to their own directories or expose command-line options. Inspect each step before running it. The station-pair audit also requires a separate `ERA5_IWV_PAIR_PIPELINE` directory with source-specific station-pair tables and helper modules. MATLAB ERA5 preprocessing requires authorised helper code on `ERA5_IWV_MATLAB_HELPERS`. Use an isolated work directory for input preparation and output. The GNSS download and DEM retrieval scripts contact external providers when run.

## Quick start

Use a Python environment with the packages in `requirements.txt`. Some preprocessing uses MATLAB. Run the synthetic check from this repository directory.

```sh
python -m pip install -r requirements.txt
python -B examples/synthetic_inference.py
```

The check creates a small CatBoost artifact, runs the research inference function and checks height eligibility and corrected IWV arithmetic. It uses synthetic data throughout.

## Evaluation

The station holdout, grouped cross-validation and independent temporal test evaluate performance against radiosondes. External GNSS comparisons use a separate collocation and evaluation workflow in `code/gnss`. Consult the paper for both sets of results and their differences. `code/grid` contains gridded inference and plotting. Full study reproduction requires the original input schemas, station tables, preprocessing helpers and archived model configurations.

## Citation

Wang, L., & Kutterer, H. Radiosonde-informed machine learning correction of ERA5 integrated water vapor: spatiotemporal generalization and external GNSS evaluation. *Atmospheric Research*, 345, 109379. Online October 2026, February 2027 issue. [Article](https://doi.org/10.1016/j.atmosres.2026.109379) · [Open-access full text at KIT](https://publikationen.bibliothek.kit.edu/en/1000198087)

The unchanged [article PDF](paper/wang-kutterer-era5-atmospheric-research.pdf) by Lingke Wang and Hansjörg Kutterer is redistributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Publisher record](https://doi.org/10.1016/j.atmosres.2026.109379)

## Archive and licence

The research scripts are adapted from the [Zenodo v1.0.0 archive](https://doi.org/10.5281/zenodo.22936890) by Lingke Wang and Hansjörg Kutterer under [CC BY 4.0](LICENSE.txt). This GitHub edition replaces machine-specific paths with configurable paths and adds documentation and a synthetic inference check. It preserves the underlying model and evaluation logic. The DOI points to the original archive.
