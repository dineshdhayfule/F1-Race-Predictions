"""
Post-Race Prediction Evaluation Module
======================================
Compares Monte Carlo race predictions against official race classifications,
evaluating classified-finisher accuracy separately from DNF/DNS outcomes.
"""

from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from apexgrid.features.season_features import classify_race_status


class PostRaceEvaluator:
    """Evaluates simulated race predictions against official race results."""

    def evaluate(self, sim_results: pd.DataFrame, actual_race_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Calculates out-of-sample evaluation metrics comparing predictions against actual race finish.
        Preserves classified-finisher MAE and rank correlation metrics, while evaluating
        DNF retirements separately (DNF Brier score, classification metrics) and handling
        DNS non-starters distinctly from in-race retirements.
        """
        act = actual_race_df.copy()
        if "Position" in act.columns:
            pos_col = "Position"
        elif "ActualFinish" in act.columns:
            pos_col = "ActualFinish"
        else:
            raise ValueError(
                "actual_race_df must contain either a 'Position' or 'ActualFinish' column."
            )
        status_col = "Status" if "Status" in act.columns else "RaceStatus"

        act["NumericFinish"] = pd.to_numeric(act[pos_col], errors="coerce")
        if status_col in act.columns:
            act["RawStatus"] = act[status_col].astype(str).str.strip()
        else:
            act["RawStatus"] = np.where(act["NumericFinish"].notna(), "Finished", "")

        merged = pd.merge(
            sim_results,
            act[["Abbreviation", "NumericFinish", "RawStatus"] + [c for c in ["Points"] if c in act.columns]],
            on="Abbreviation",
        )
        status_cats = merged["RawStatus"].apply(classify_race_status)
        merged["IsDNS"] = status_cats == "DNS"
        merged["IsClassified"] = merged["NumericFinish"].notna() & (status_cats == "FINISHED")
        merged["IsDNF"] = status_cats == "RETIRED"

        starters = merged[~merged["IsDNS"]].copy()
        classified = merged[merged["IsClassified"]].copy().sort_values("NumericFinish").reset_index(drop=True)
        retirements = merged[merged["IsDNF"]].copy()
        dns_drivers = merged[merged["IsDNS"]].copy()

        if "ExpectedFinish" in classified.columns:
            expected_finish = pd.to_numeric(classified["ExpectedFinish"], errors="coerce")
            valid_expected = classified[np.isfinite(expected_finish)].copy()
            valid_expected["ExpectedFinish"] = expected_finish.loc[valid_expected.index]
        else:
            valid_expected = classified.iloc[:0].copy()

        if not valid_expected.empty:
            expected_values = pd.to_numeric(valid_expected["ExpectedFinish"], errors="coerce")
            mae_exp = float(np.mean(np.abs(expected_values - valid_expected["NumericFinish"])))
        else:
            mae_exp = np.nan

        if not classified.empty:
            if "PredictedPosition" in classified.columns:
                pred_pos_vals = pd.to_numeric(classified["PredictedPosition"], errors="coerce")
                valid_pred = classified[np.isfinite(pred_pos_vals)].copy()
            else:
                pred_pos_vals = pd.Series(dtype=float)
                valid_pred = classified.iloc[:0].copy()
            if not valid_pred.empty:
                mae_pred = float(np.mean(np.abs(pred_pos_vals.loc[valid_pred.index] - valid_pred["NumericFinish"])))
            else:
                mae_pred = np.nan
            if (
                len(valid_expected) >= 2
                and valid_expected["ExpectedFinish"].nunique() >= 2
                and valid_expected["NumericFinish"].nunique() >= 2
            ):
                spearman_stat = float(
                    spearmanr(valid_expected["ExpectedFinish"], valid_expected["NumericFinish"]).statistic
                )
            else:
                spearman_stat = np.nan
            top1_act = set(classified.sort_values("NumericFinish").head(1)["Abbreviation"])
            top3_act = set(classified.sort_values("NumericFinish").head(3)["Abbreviation"])
            top5_act = set(classified.sort_values("NumericFinish").head(5)["Abbreviation"])
            top10_act = set(classified.sort_values("NumericFinish").head(10)["Abbreviation"])
        else:
            mae_exp, mae_pred, spearman_stat = np.nan, np.nan, np.nan
            top1_act, top3_act, top5_act, top10_act = set(), set(), set(), set()

        if "PredictedPosition" in sim_results.columns:
            valid_pred_rows = sim_results.dropna(subset=["PredictedPosition"]).sort_values("PredictedPosition")
            top1_pred = set(valid_pred_rows.head(1)["Abbreviation"])
            top3_pred = set(valid_pred_rows.head(3)["Abbreviation"])
            top5_pred = set(valid_pred_rows.head(5)["Abbreviation"])
            top10_pred = set(valid_pred_rows.head(10)["Abbreviation"])
        else:
            top1_pred, top3_pred, top5_pred, top10_pred = set(), set(), set(), set()

        if not classified.empty and "Top3Probability" in classified.columns:
            p_pred_podium = pd.to_numeric(classified["Top3Probability"], errors="coerce") / 100.0
            valid_brier = p_pred_podium.notna()
            if valid_brier.any():
                y_true_podium = (classified.loc[valid_brier, "NumericFinish"] <= 3).astype(int)
                brier_podium = float(np.mean((p_pred_podium.loc[valid_brier] - y_true_podium) ** 2))
            else:
                brier_podium = np.nan
        else:
            brier_podium = np.nan

        dnf_brier_score = np.nan
        dnf_accuracy = np.nan
        if not starters.empty and "DNFProbability" in starters.columns:
            dnf_probabilities = pd.to_numeric(starters["DNFProbability"], errors="coerce")
            valid_dnf = starters.loc[dnf_probabilities.notna()].copy()
            p_pred_dnf = pd.to_numeric(valid_dnf["DNFProbability"], errors="coerce") / 100.0
            y_actual_dnf = valid_dnf["IsDNF"].astype(int)
            valid_finite = np.isfinite(p_pred_dnf)
            p_pred_dnf = p_pred_dnf[valid_finite]
            y_actual_dnf = y_actual_dnf[valid_finite]
        else:
            p_pred_dnf = pd.Series(dtype=float)
            y_actual_dnf = pd.Series(dtype=int)
        if len(p_pred_dnf):
            dnf_brier_score = float(np.mean((p_pred_dnf - y_actual_dnf) ** 2))
            dnf_accuracy = float(np.mean((p_pred_dnf >= 0.5) == y_actual_dnf))

        if "PredictedPosition" in retirements.columns:
            ret_pred_pos = pd.to_numeric(retirements["PredictedPosition"], errors="coerce")
            retiring_top_predicted = retirements.loc[ret_pred_pos <= 3, "Abbreviation"].tolist()
        else:
            retiring_top_predicted = []

        return {
            "mae_expected": mae_exp,
            "mae_predicted": mae_pred,
            "spearman_rank_corr": spearman_stat,
            "top1_overlap": len(top1_pred & top1_act),
            "top3_overlap": len(top3_pred & top3_act),
            "top5_overlap": len(top5_pred & top5_act),
            "top10_overlap": len(top10_pred & top10_act),
            "podium_brier_score": brier_podium,
            "dnf_brier_score": dnf_brier_score,
            "dnf_accuracy": dnf_accuracy,
            "starters_count": len(starters),
            "classified_count": len(classified),
            "retirements_count": len(retirements),
            "dns_count": len(dns_drivers),
            "evaluated_drivers": len(merged),
            "retiring_top_predicted": retiring_top_predicted,
        }
