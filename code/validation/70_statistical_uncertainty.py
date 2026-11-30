"""Reviewer 1 Comment 6: pair-clustered uncertainty analysis only."""
from __future__ import annotations
import os

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

INPUT = Path(
    os.path.join(os.environ.get('ERA5_IWV_PAIR_PIPELINE', 'pair_pipeline'), 'igra_ngl_validation_design', 'primary98_rs_gnss_iwv_pairs_with_ml.csv')
)
OUT = Path(os.path.join(os.environ.get('ERA5_IWV_ROOT', '.'), 'reviewer_revision', 'R1C6'))
PAIR_KEYS = ["radiosonde_source", "radiosonde", "gnss"]
N_PAIRS, N_OBS, N_BOOT, SEED = 95, 47418, 2000, 42


def load_final():
    d = pd.read_csv(INPUT)
    d = d[(d.status == "PASS") & d.ml_iwv_at_gnss_mm.notna()].copy()
    counts = d.groupby(PAIR_KEYS, dropna=False).size().rename("pair_n").reset_index()
    d = d.merge(counts[counts.pair_n >= 30][PAIR_KEYS], on=PAIR_KEYS,
                how="inner", validate="many_to_one")
    d["pair_id"] = (d.radiosonde_source.astype(str) + "::" +
                    d.radiosonde.astype(str) + "--" + d.gnss.astype(str))
    if d.pair_id.nunique() != N_PAIRS or len(d) != N_OBS:
        raise RuntimeError(f"Expected {N_PAIRS}/{N_OBS}, got {d.pair_id.nunique()}/{len(d)}")
    return d


def pair_sufficient_statistics(d):
    x = d[["pair_id", "gnss_iwv_mm", "ml_iwv_at_gnss_mm", "rs_iwv_mm"]].copy()
    x["e_corrected"] = x.ml_iwv_at_gnss_mm - x.gnss_iwv_mm
    x["e_rs"] = x.rs_iwv_mm - x.gnss_iwv_mm
    return x.groupby("pair_id", sort=True).agg(
        n=("e_corrected", "size"),
        corrected_ss=("e_corrected", lambda v: float(np.sum(np.square(v)))),
        rs_ss=("e_rs", lambda v: float(np.sum(np.square(v)))),
        corrected_sa=("e_corrected", lambda v: float(np.sum(np.abs(v)))),
        rs_sa=("e_rs", lambda v: float(np.sum(np.abs(v)))),
    ).reset_index()


def calculate_from_counts(stats, counts):
    n = counts @ stats.n.to_numpy(float)
    corrected_rmse = np.sqrt((counts @ stats.corrected_ss.to_numpy(float)) / n)
    rs_rmse = np.sqrt((counts @ stats.rs_ss.to_numpy(float)) / n)
    corrected_mae = (counts @ stats.corrected_sa.to_numpy(float)) / n
    rs_mae = (counts @ stats.rs_sa.to_numpy(float)) / n
    return np.column_stack([corrected_rmse, rs_rmse, rs_rmse-corrected_rmse,
                            corrected_mae, rs_mae, rs_mae-corrected_mae])


def pformat(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3g}"


def ci(x):
    return np.percentile(x, [2.5, 97.5])


def main():
    d = load_final()
    stats = pair_sufficient_statistics(d)
    if len(stats) != N_PAIRS:
        raise RuntimeError("Pair sufficient-statistics table is not 95 rows")

    identity = np.ones((1, N_PAIRS), dtype=int)
    point = calculate_from_counts(stats, identity)[0]
    rng = np.random.default_rng(SEED)
    sampled = rng.multinomial(N_PAIRS, np.full(N_PAIRS, 1/N_PAIRS), size=N_BOOT)
    boot = calculate_from_counts(stats, sampled)
    cis = np.apply_along_axis(ci, 0, boot)

    pair = stats.copy()
    pair["corrected_rmse"] = np.sqrt(pair.corrected_ss/pair.n)
    pair["rs_rmse"] = np.sqrt(pair.rs_ss/pair.n)
    pair["corrected_mae"] = pair.corrected_sa/pair.n
    pair["rs_mae"] = pair.rs_sa/pair.n
    pair["rmse_difference"] = pair.rs_rmse-pair.corrected_rmse
    pair["mae_difference"] = pair.rs_mae-pair.corrected_mae

    better_rmse = int((pair.rmse_difference > 0).sum())
    better_mae = int((pair.mae_difference > 0).sum())
    # Regression check for the official physical-station/epoch de-duplicated model.
    if (better_rmse, better_mae) != (72, 63):
        raise RuntimeError(f"Improvement-frequency mismatch: {better_rmse}/{better_mae}")
    wr = wilcoxon(pair.rs_rmse, pair.corrected_rmse, alternative="two-sided")
    wa = wilcoxon(pair.rs_mae, pair.corrected_mae, alternative="two-sided")
    br = binomtest(better_rmse, N_PAIRS, p=0.5, alternative="two-sided")
    ba = binomtest(better_mae, N_PAIRS, p=0.5, alternative="two-sided")

    lines = [
        "Cluster bootstrap:",
        f"Corrected RMSE = {point[0]:.2f} mm (95% CI {cis[0,0]:.2f}-{cis[1,0]:.2f} mm)",
        f"Nearby-RS RMSE = {point[1]:.2f} mm (95% CI {cis[0,1]:.2f}-{cis[1,1]:.2f} mm)",
        f"RMSE difference = {point[2]:.2f} mm",
        f"95% CI of RMSE difference = {cis[0,2]:.2f}-{cis[1,2]:.2f} mm",
        "",
        f"Corrected MAE = {point[3]:.2f} mm (95% CI {cis[0,3]:.2f}-{cis[1,3]:.2f} mm)",
        f"Nearby-RS MAE = {point[4]:.2f} mm (95% CI {cis[0,4]:.2f}-{cis[1,4]:.2f} mm)",
        f"MAE difference = {point[5]:.2f} mm",
        f"95% CI of MAE difference = {cis[0,5]:.2f}-{cis[1,5]:.2f} mm",
        "",
        "Pair-level test:",
        f"Median RMSE difference = {pair.rmse_difference.median():.2f} mm",
        f"Wilcoxon {pformat(wr.pvalue)}",
        f"Median MAE difference = {pair.mae_difference.median():.2f} mm",
        f"Wilcoxon {pformat(wa.pvalue)}",
        "",
        "Improvement frequency:",
        f"RMSE: {better_rmse}/{N_PAIRS} ({100*better_rmse/N_PAIRS:.1f}%), binomial {pformat(br.pvalue)}",
        f"MAE: {better_mae}/{N_PAIRS} ({100*better_mae/N_PAIRS:.1f}%), binomial {pformat(ba.pvalue)}",
        "",
        "Station-weighted summary:",
        f"Corrected RMSE: mean = {pair.corrected_rmse.mean():.2f} mm; median = {pair.corrected_rmse.median():.2f} mm",
        f"Nearby-RS RMSE: mean = {pair.rs_rmse.mean():.2f} mm; median = {pair.rs_rmse.median():.2f} mm",
        f"Corrected MAE: mean = {pair.corrected_mae.mean():.2f} mm; median = {pair.corrected_mae.median():.2f} mm",
        f"Nearby-RS MAE: mean = {pair.rs_mae.mean():.2f} mm; median = {pair.rs_mae.median():.2f} mm",
        "",
        "Main conclusion:",
        "PLACEHOLDER",
        "",
        f"Method note: {N_BOOT} station-pair clustered bootstrap replicates, seed={SEED}; all epochs from a sampled pair were retained together. Statistical units for Wilcoxon and binomial tests were the 95 station pairs.",
    ]
    supported = (cis[0,2] > 0 and cis[0,5] > 0 and wr.pvalue < .05 and
                 wa.pvalue < .05 and br.pvalue < .05 and ba.pvalue < .05)
    conclusion = ("The improvement remains statistically supported when station pairs rather than individual epochs are treated as independent units: both clustered-bootstrap difference intervals exclude zero, and the paired Wilcoxon and improvement-frequency tests are significant."
                  if supported else
                  "The evidence is mixed when station pairs rather than individual epochs are treated as independent units; the confidence intervals and pair-level tests above should be interpreted individually.")
    lines[lines.index("PLACEHOLDER")] = conclusion
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"R1C6_statistical_uncertainty_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("R1C6 COMPLETE", flush=True)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
