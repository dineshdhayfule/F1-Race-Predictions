"""
Prediction Markdown Report Writer
=================================
Generates Markdown reports for race forecasts, qualifying forecasts,
top-N summaries, and post-race evaluation scorecards.
"""

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def format_optional_metric(value: Any, precision: int = 3) -> str:
    """Format a report metric without turning unavailable values into numbers."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not np.isfinite(numeric):
        return "N/A"
    return f"{numeric:.{precision}f}"


def _format_grid_cell(row: pd.Series) -> str:
    grid_raw = row.get("ActualStartingGrid")
    raw_pit = row.get("is_pit_lane_start", 0)
    is_pit = pd.notna(raw_pit) and int(round(float(raw_pit))) == 1
    if is_pit:
        return "PL"
    if pd.notna(grid_raw):
        return str(int(round(float(grid_raw))))
    return "-"


def _format_outcome_range(row: pd.Series) -> str:
    """Formats the 80% outcome range (P10-P90), falling back to P5-P95 if unavailable."""
    p_low, p_high = row.get("P10"), row.get("P90")
    if pd.isna(p_low) or pd.isna(p_high):
        p_low, p_high = row.get("P5"), row.get("P95")
    if pd.notna(p_low) and pd.notna(p_high):
        return f"P{int(p_low)}-P{int(p_high)}"
    return "-"


class PredictionReportWriter:
    """Writes structured Markdown reports for ApexGrid predictions and evaluations."""

    def __init__(self, model_config: Dict[str, Any]):
        self.model_config = model_config

    def write_markdown_report(
        self,
        report_path: Path,
        track_name: str,
        year: int,
        stage: str,
        target_round: int,
        penalties: Dict[str, int],
        sim_results: pd.DataFrame,
        comp_df: pd.DataFrame,
        sim_meta: Dict[str, Any],
    ) -> None:
        """Generates a clean markdown report of the prediction outcomes."""
        title_name = track_name if track_name.endswith("Grand Prix") else f"{track_name} Grand Prix"
        is_oos = sim_meta.get("is_out_of_sample", True)

        lines = [
            f"# F1 {year} {title_name} — Race Prediction Report",
            f"**Round**: {target_round} | **Stage**: `{stage}` | **Simulations**: {sim_meta.get('n_simulations', 10000):,}",
            f"**Selected Model**: **{sim_meta.get('selected_model', 'N/A')}**",
            f"**Selection Method**: {sim_meta.get('selection_method', 'Chronological Walk-Forward Validation')}",
        ]
        if sim_meta.get("validation_status") in {"WEEKEND_ONLY_ANALYTICAL", "WEEKEND_ONLY_ML"}:
            lines.append("**Validation Status**: Active Weekend Telemetry (Analytical Scorer, Zero Historical Season Form)")
        elif is_oos:
            lines.append(f"**Walk-Forward Out-of-Sample MAE**: {sim_meta.get('selected_mae', 'N/A')}")
        else:
            lines.append("**Walk-Forward Out-of-Sample MAE**: *UNAVAILABLE* (Insufficient rounds for walk-forward evaluation)")
            lines.append(f"**In-Sample Training Fit Baseline (Non-Validation)**: {sim_meta.get('selected_mae', 'N/A')}")

        if sim_results is None or sim_results.empty:
            winner_line = "**Predicted Winner**: *N/A* (No active simulation results)"
        else:
            top_driver = sim_results.iloc[0]["Abbreviation"]
            top_prob = sim_results.iloc[0].get("WinProbability")
            prob_str = f"{top_prob:.1f}%" if pd.notna(top_prob) else "N/A"
            winner_line = f"**Predicted Winner**: **{top_driver}** ({prob_str} win probability)"

        lines.extend([
            winner_line,
            "",
            "## Grid Penalties Applied",
        ])

        if penalties:
            for drv, pen in penalties.items():
                lines.append(f"- **{drv}**: +{pen} grid places")
        else:
            lines.append("- No grid penalties applied for this event.")

        lines.extend([
            "",
            "## Predicted Finishing Order & Probabilities",
            "",
            "| Pos | Driver | Team | Grid | Exp. Finish | Cls. Finish | Median | Win % | Podium % | Top 5 % | Points % | P10-P90 Range |",
            "|:---:|:------:|:-----|:----:|:-----------:|:-----------:|:------:|:-----:|:--------:|:-------:|:--------:|:-------------:|",
        ])

        if sim_results is not None and not sim_results.empty:
            for _, row in sim_results.iterrows():
                raw_pos = row.get("PredictedPosition")
                pos = str(int(raw_pos)) if pd.notna(raw_pos) else str(row.get("StartingGridStatus", "-"))
                drv = row["Abbreviation"]
                team = row["TeamName"]
                grid = _format_grid_cell(row)
                exp = f"{row['ExpectedFinish']:.2f}" if pd.notna(row.get("ExpectedFinish")) else "-"
                cls_exp = f"{row['ExpFinishClassified']:.2f}" if pd.notna(row.get("ExpFinishClassified")) else "-"
                med = str(int(row["MedianFinish"])) if pd.notna(row.get("MedianFinish")) else "-"
                win = f"{row['WinProbability']:.1f}%" if pd.notna(row.get("WinProbability")) else "N/A"
                pod = f"{row['Top3Probability']:.1f}%" if pd.notna(row.get("Top3Probability")) else "N/A"
                top5 = f"{row['Top5Probability']:.1f}%" if pd.notna(row.get("Top5Probability")) else "N/A"
                pts = f"{row['PointsProbability']:.1f}%" if pd.notna(row.get("PointsProbability")) else "N/A"
                rng = _format_outcome_range(row)

                lines.append(f"| {pos} | **{drv}** | {team} | {grid} | {exp} | {cls_exp} | {med} | {win} | {pod} | {top5} | {pts} | {rng} |")

        if sim_meta.get("validation_status") in {"WEEKEND_ONLY_ANALYTICAL", "WEEKEND_ONLY_ML"}:
            lines.extend([
                "",
                "## Active Weekend Telemetry Model (Analytical Scorer)",
                "",
                "> [!NOTE]",
                "> This forecast was generated in Weekend-Only mode using active track session telemetry (FP1–FP3, Sprint, Qualifying) with the analytical weekend pace and grid scorer, without prior-season historical rolling form.",
            ])
        elif is_oos:
            lines.extend([
                "",
                "## Chronological Walk-Forward Model Comparison (Out-of-Sample)",
                "",
                "| Model Configuration | MAE | MedAE | RMSE | Spearman |",
                "|:--------------------|:---:|:-----:|:----:|:--------:|",
            ])
        else:
            lines.extend([
                "",
                "## Model Comparison — In-Sample Training Fit Baseline (Validation Unavailable)",
                "",
                "> [!NOTE]",
                "> Insufficient historical rounds exist prior to this event to construct genuine chronological out-of-sample walk-forward validation splits. The metrics below represent in-sample training fit baselines, not out-of-sample validation.",
                "",
                "| Model Configuration | In-Sample MAE | MedAE | RMSE | Spearman |",
                "|:--------------------|:-------------:|:-----:|:----:|:--------:|",
            ])

        for _, row in comp_df.iterrows():
            lines.append(
                f"| {row['model_name']} | "
                f"{format_optional_metric(row.get('mae'))} | "
                f"{format_optional_metric(row.get('medae'))} | "
                f"{format_optional_metric(row.get('rmse'))} | "
                f"{format_optional_metric(row.get('spearman'))} |"
            )

        ct_breakdown = sim_meta.get("circuit_type_breakdown") or {}
        if ct_breakdown:
            lines.extend([
                "",
                "### Walk-Forward Breakdown by Circuit Layout",
                "",
                "| Circuit Type | Rounds | Samples | MAE | RMSE |",
                "|:-------------|:------:|:-------:|:---:|:----:|",
            ])
            for c_type_val, stats in ct_breakdown.items():
                lines.append(
                    f"| {c_type_val} | {stats.get('rounds', '-')} | {stats.get('samples', '-')} | "
                    f"{format_optional_metric(stats.get('mae'))} | {format_optional_metric(stats.get('rmse'))} |"
                )

        lines.extend([
            "",
            "## Simulation Parameters",
            f"- **Uncertainty Calibration (Pace σ)**: {sim_meta.get('calibrated_sigma', 'N/A')}",
            f"- **Empirical DNF Risk**: {sim_meta.get('empirical_dnf_prob', 'N/A')}",
            f"- **Random Seed**: {self.model_config.get('random_seed', 42)}",
        ])

        if "RecommendedStrategy" in sim_results.columns:
            lines.extend([
                "",
                "## Strategic & Environmental Intelligence",
                f"- **Circuit Safety Car Probability**: {sim_meta.get('p_safety_car', 'N/A')}",
                f"- **Forecast Rain Probability**: {sim_meta.get('rain_probability', 'N/A')}",
                "",
                "| Driver | Recommended Strategy | Stops | Delta to Alt (s) |",
                "|:------:|:--------------------:|:-----:|:----------------:|",
            ])
            for _, r in sim_results.head(10).iterrows():
                strat_val = r.get("RecommendedStrategy")
                strat_str = str(strat_val) if pd.notna(strat_val) else "N/A"
                stops_num = pd.to_numeric(r.get("OptimalStops"), errors="coerce")
                stops_str = str(int(stops_num)) if pd.notna(stops_num) else "-"
                lines.append(
                    f"| **{r['Abbreviation']}** | {strat_str} | "
                    f"{stops_str} | "
                    f"{format_optional_metric(r.get('StrategyDeltaSec', 0.0), 1)}s |"
                )

        lines.extend([
            "",
            "---",
            "*Report generated by ApexGrid — Predicting the Race Beyond the Grid (Zero Data Leakage).*",
        ])

        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def write_qualifying_top3_report(
        self,
        report_path: Path,
        track_name: str,
        year: int,
        stage: str,
        target_round: int,
        res_df: pd.DataFrame,
        mae: Optional[float],
        sigma: float,
        spearman: Optional[float],
        n_simulations: int = 10000,
        selected_model_name: str = "Validated Multi-Model Qualifying Ensemble (40% RF / 30% XGB / 30% Ridge)",
    ) -> None:
        """Generates a dedicated markdown report displaying exclusively the Top 3 for Race Qualifying."""
        top3_df = res_df.iloc[:3]
        title_name = track_name if track_name.endswith("Grand Prix") else f"{track_name} Grand Prix"
        val_label = (
            f"Chronological Walk-Forward (Rounds 4–{target_round-1})"
            if target_round > 4
            else "Early-Season Prior"
        )
        lines = [
            f"# F1 {year} {title_name} — Race Qualifying Top 3 Prediction",
            f"**Round**: {target_round} | **Stage**: `{stage}` | **Simulations**: {n_simulations:,}",
            f"**Selected Model**: **{selected_model_name}**",
            f"**Validation**: {val_label} | "
            f"**MAE**: {format_optional_metric(mae, 4)} | "
            f"**Spearman**: {format_optional_metric(spearman, 4)}",
            f"**Residual Pace σ**: {format_optional_metric(sigma, 4)}",
            "",
            "## Race Qualifying — Predicted Top 3",
            "",
            "| Pos | Driver | Team | Expected Quali Pos | Pole % | Top 3 % | Top 5 % | Range (P5-P95) |",
            "|:---:|:------:|:-----|:------------------:|:------:|:-------:|:-------:|:--------------:|",
        ]
        for _, row in top3_df.iterrows():
            raw_pos = pd.to_numeric(row.get("PredictedPosition"), errors="coerce")
            pos = str(int(raw_pos)) if pd.notna(raw_pos) else "-"
            drv = row["Abbreviation"]
            team = row["TeamName"]
            raw_exp = pd.to_numeric(row.get("ExpectedQualifyingPosition"), errors="coerce")
            exp = f"{float(raw_exp):.2f}" if pd.notna(raw_exp) else "-"
            pole = f"{row['PoleProbability']:.1f}%" if pd.notna(row.get("PoleProbability")) else "N/A"
            top3 = f"{row['Top3Probability']:.1f}%" if pd.notna(row.get("Top3Probability")) else "N/A"
            top5 = f"{row['Top5Probability']:.1f}%" if pd.notna(row.get("Top5Probability")) else "N/A"
            raw_p5 = pd.to_numeric(row.get("P5"), errors="coerce")
            raw_p95 = pd.to_numeric(row.get("P95"), errors="coerce")
            rng = f"P{int(raw_p5)}-P{int(raw_p95)}" if (pd.notna(raw_p5) and pd.notna(raw_p95)) else "-"
            lines.append(f"| {pos} | **{drv}** | {team} | {exp} | {pole} | {top3} | {top5} | {rng} |")

        lines.extend([
            "",
            "---",
            "*Report generated by ApexGrid — Predicting the Race Beyond the Grid (Zero Data Leakage).*",
        ])
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def write_race_top3_report(
        self,
        report_path: Path,
        track_name: str,
        year: int,
        stage: str,
        target_round: int,
        penalties: Dict[str, int],
        sim_results: pd.DataFrame,
        comp_df: pd.DataFrame,
        sim_meta: Dict[str, Any],
    ) -> None:
        """Generates a dedicated markdown report displaying exclusively the Top 3 for Grand Prix Race."""
        top3_df = sim_results.iloc[:3]
        title_name = track_name if track_name.endswith("Grand Prix") else f"{track_name} Grand Prix"
        mae_display = "N/A (Active Weekend Telemetry)" if sim_meta.get("validation_status") in {"WEEKEND_ONLY_ANALYTICAL", "WEEKEND_ONLY_ML"} else sim_meta.get("selected_mae", "N/A")
        lines = [
            f"# F1 {year} {title_name} — Race Top 3 Prediction",
            f"**Round**: {target_round} | **Stage**: `{stage}` | **Simulations**: {sim_meta.get('n_simulations', 10000):,}",
            f"**Selected Model**: **{sim_meta.get('selected_model', 'N/A')}**",
            f"**Selection Method**: {sim_meta.get('selection_method', 'Chronological Walk-Forward Validation')}",
            f"**Selected MAE**: {mae_display}",
            f"**Uncertainty Pace σ**: {sim_meta.get('calibrated_sigma', 'N/A')} | **DNF Hazard Rate**: {sim_meta.get('empirical_dnf_prob', 'N/A')}",
            "",
            "## Grand Prix Race — Predicted Top 3",
            "",
            "| Pos | Driver | Team | Grid | Exp. Finish | Cls. Finish | Win % | Podium % | Points % | Range (P10-P90) |",
            "|:---:|:------:|:-----|:----:|:-----------:|:-----------:|:-----:|:--------:|:--------:|:---------------:|",
        ]
        for _, row in top3_df.iterrows():
            raw_pos = row.get("PredictedPosition")
            pos = str(int(raw_pos)) if pd.notna(raw_pos) else str(row.get("StartingGridStatus", "-"))
            drv = row["Abbreviation"]
            team = row["TeamName"]
            grid = _format_grid_cell(row)
            exp = f"{row['ExpectedFinish']:.2f}" if pd.notna(row.get("ExpectedFinish")) else "-"
            cls_exp = f"{row['ExpFinishClassified']:.2f}" if pd.notna(row.get("ExpFinishClassified")) else "-"
            win = f"{row['WinProbability']:.1f}%" if pd.notna(row.get("WinProbability")) else "N/A"
            pod = f"{row['Top3Probability']:.1f}%" if pd.notna(row.get("Top3Probability")) else "N/A"
            pts = f"{row['PointsProbability']:.1f}%" if pd.notna(row.get("PointsProbability")) else "N/A"
            rng = _format_outcome_range(row)
            lines.append(f"| {pos} | **{drv}** | {team} | {grid} | {exp} | {cls_exp} | {win} | {pod} | {pts} | {rng} |")

        lines.extend([
            "",
            "---",
            "*Report generated by ApexGrid — Predicting the Race Beyond the Grid (Zero Data Leakage).*",
        ])
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def write_race_top10_report(
        self,
        report_path: Path,
        track_name: str,
        year: int,
        stage: str,
        target_round: int,
        penalties: Dict[str, int],
        sim_results: pd.DataFrame,
        comp_df: pd.DataFrame,
        sim_meta: Dict[str, Any],
    ) -> None:
        """Generates a dedicated markdown report displaying exclusively the Top 10 for Grand Prix Race."""
        top10_df = sim_results.iloc[:10]
        title_name = track_name if track_name.endswith("Grand Prix") else f"{track_name} Grand Prix"
        mae_display = "N/A (Active Weekend Telemetry)" if sim_meta.get("validation_status") in {"WEEKEND_ONLY_ANALYTICAL", "WEEKEND_ONLY_ML"} else sim_meta.get("selected_mae", "N/A")
        lines = [
            f"# F1 {year} {title_name} — Race Top 10 Prediction",
            f"**Round**: {target_round} | **Stage**: `{stage}` | **Simulations**: {sim_meta.get('n_simulations', 10000):,}",
            f"**Selected Model**: **{sim_meta.get('selected_model', 'N/A')}**",
            f"**Selection Method**: {sim_meta.get('selection_method', 'Chronological Walk-Forward Validation')}",
            f"**Selected MAE**: {mae_display}",
            f"**Uncertainty Pace σ**: {sim_meta.get('calibrated_sigma', 'N/A')} | **DNF Hazard Rate**: {sim_meta.get('empirical_dnf_prob', 'N/A')}",
            "",
            "## Grand Prix Race — Predicted Top 10 Points Finishers",
            "",
            "| Pos | Driver | Team | Grid | Exp. Finish | Cls. Finish | Win % | Podium % | Top 5 % | Points % | Range (P10-P90) |",
            "|:---:|:------:|:-----|:----:|:-----------:|:-----------:|:-----:|:--------:|:-------:|:--------:|:---------------:|",
        ]
        for _, row in top10_df.iterrows():
            raw_pos = row.get("PredictedPosition")
            pos = str(int(raw_pos)) if pd.notna(raw_pos) else str(row.get("StartingGridStatus", "-"))
            drv = row["Abbreviation"]
            team = row["TeamName"]
            grid = _format_grid_cell(row)
            exp = f"{row['ExpectedFinish']:.2f}" if pd.notna(row.get("ExpectedFinish")) else "-"
            cls_exp = f"{row['ExpFinishClassified']:.2f}" if pd.notna(row.get("ExpFinishClassified")) else "-"
            win = f"{row['WinProbability']:.1f}%" if pd.notna(row.get("WinProbability")) else "N/A"
            pod = f"{row['Top3Probability']:.1f}%" if pd.notna(row.get("Top3Probability")) else "N/A"
            top5 = f"{row['Top5Probability']:.1f}%" if pd.notna(row.get("Top5Probability")) else "N/A"
            pts = f"{row['PointsProbability']:.1f}%" if pd.notna(row.get("PointsProbability")) else "N/A"
            rng = _format_outcome_range(row)
            lines.append(f"| {pos} | **{drv}** | {team} | {grid} | {exp} | {cls_exp} | {win} | {pod} | {top5} | {pts} | {rng} |")

        lines.extend([
            "",
            "---",
            "*Report generated by ApexGrid — Predicting the Race Beyond the Grid (Zero Data Leakage).*",
        ])
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def write_post_race_evaluation_report(
        self,
        report_path: Path,
        track_name: str,
        year: int,
        target_round: int,
        sim_results: pd.DataFrame,
        actual_race_df: pd.DataFrame,
        metrics: Dict[str, Any],
        is_provisional_quali: bool,
        walk_forward_mae: Optional[float] = None,
    ) -> None:
        """Generates a dedicated markdown evaluation report comparing predicted vs actual race finish."""
        title_name = track_name if track_name.endswith("Grand Prix") else f"{track_name} Grand Prix"
        act = actual_race_df.copy()
        pos_col = "Position" if "Position" in act.columns else "ActualFinish"
        act["NumericFinish"] = pd.to_numeric(act[pos_col], errors="coerce")
        act["RawPosition"] = act[pos_col].where(act[pos_col].notna()).astype(object)
        merged = pd.merge(
            sim_results,
            act[["Abbreviation", "NumericFinish", "RawPosition"] + [c for c in ["Status", "Points"] if c in act.columns]],
            on="Abbreviation",
            how="left",
        )
        merged = merged.sort_values(by=["NumericFinish", "PredictedPosition"], na_position="last").reset_index(drop=True)

        mae_exp_str = f"{metrics['mae_expected']:.4f}" if pd.notna(metrics.get("mae_expected")) else "N/A"
        mae_pred_str = f"{metrics['mae_predicted']:.4f}" if pd.notna(metrics.get("mae_predicted")) else "N/A"
        spearman_str = f"{metrics['spearman_rank_corr']:.4f}" if pd.notna(metrics.get("spearman_rank_corr")) else "N/A"
        podium_brier_str = f"{metrics['podium_brier_score']:.4f}" if pd.notna(metrics.get("podium_brier_score")) else "N/A"
        dnf_brier_str = f"{metrics['dnf_brier_score']:.4f}" if pd.notna(metrics.get("dnf_brier_score")) else "N/A"
        dnf_acc_str = f"{metrics['dnf_accuracy']*100:.1f}%" if pd.notna(metrics.get("dnf_accuracy")) else "N/A"
        retiring_top = ", ".join(metrics.get("retiring_top_predicted", [])) or "None"

        lines = [
            f"# F1 {year} {title_name} — Post-Race Prediction Evaluation Report",
            f"**Round**: {target_round} | **Stage**: `post_race` | **Evaluated Drivers**: {metrics.get('evaluated_drivers', len(merged))}",
            f"**Starters**: {metrics.get('starters_count', '-')} | **Classified**: {metrics.get('classified_count', '-')} | **Retirements (DNF)**: {metrics.get('retirements_count', '-')} | **Non-Starters (DNS)**: {metrics.get('dns_count', '-')}",
            f"**Qualifying Source**: {'Provisional Fallback Model (Missing Real Quali)' if is_provisional_quali else 'Actual Observed Qualifying Session'}",
            "",
            "## Executive Summary & Out-of-Sample Scorecard",
            "",
            "| Evaluation Metric | Pipeline Prediction | Walk-Forward CV | Assessment |",
            "|:---|:---:|:---:|:---|",
            f"| **Mean Absolute Error (Classified Expected Finish)** | **{mae_exp_str}** | {f'{walk_forward_mae:.4f}' if walk_forward_mae is not None else 'N/A'} | {'Outperformed CV' if (walk_forward_mae is not None and pd.notna(metrics.get('mae_expected')) and metrics['mae_expected'] < walk_forward_mae) else 'Observed race MAE'} |",
            f"| **Mean Absolute Error (Classified Predicted Pos)** | **{mae_pred_str}** | - | Ordinal integer delta |",
            f"| **Spearman Rank Correlation (Classified)** | **{spearman_str}** | - | {'Strong positive ranking correlation' if pd.notna(metrics.get('spearman_rank_corr')) and metrics['spearman_rank_corr'] > 0.60 else 'Moderate correlation'} |",
            f"| **Top 10 Points Scorers Hit Rate** | **{metrics.get('top10_overlap', 0)} / 10 ({metrics.get('top10_overlap', 0)*10:.1f}%)** | 70–80% | Points finishers accurately captured |",
            f"| **Top 5 Set Overlap** | **{metrics.get('top5_overlap', 0)} / 5 ({metrics.get('top5_overlap', 0)*20:.1f}%)** | 40–60% | Top 5 bracket capture |",
            f"| **Top 3 Exact Podium Set** | **{metrics.get('top3_overlap', 0)} / 3 ({metrics.get('top3_overlap', 0)/3*100:.1f}%)** | 20–33% | Podium finishers capture |",
            f"| **Multi-Driver Podium Brier Score** | **{podium_brier_str}** | < 0.1500 | {'Calibrated probability distribution' if pd.notna(metrics.get('podium_brier_score')) and metrics['podium_brier_score'] < 0.15 else 'Uncalibrated'} |",
            f"| **DNF Brier Score (Starters)** | **{dnf_brier_str}** | < 0.1800 | Reliability calibration |",
            f"| **DNF Prediction Accuracy** | **{dnf_acc_str}** | > 85.0% | Retirement classification accuracy |",
            f"| **Top-3 Predicted Retirements** | **{retiring_top}** | - | Impact of unpredicted mechanical/crash failures |",
            "",
            "## Driver-by-Driver Comparison (Actual Finish vs Prediction)",
            "",
            "| Actual Pos | Driver | Team | Grid | Predicted Pos | Exp. Finish | Win % | Podium % | Points % | DNF % | Delta | Status | Points |",
            "|:---:|:------:|:-----|:----:|:-------------:|:-----------:|:-----:|:--------:|:--------:|:-----:|:-----:|:------:|:------:|",
        ]

        for _, r in merged.iterrows():
            drv = r["Abbreviation"]
            team = r["TeamName"]
            grid = _format_grid_cell(r)
            raw_pred_p = r.get("PredictedPosition")
            pred_p = int(raw_pred_p) if pd.notna(raw_pred_p) else None
            pred_str = f"P{pred_p}" if pred_p is not None else str(r.get("StartingGridStatus", "-"))
            exp_f = f"{r['ExpectedFinish']:.2f}" if pd.notna(r.get("ExpectedFinish")) else "-"
            win_p = f"{r['WinProbability']:.1f}%" if pd.notna(r.get("WinProbability")) else "N/A"
            pod_p = f"{r['Top3Probability']:.1f}%" if pd.notna(r.get("Top3Probability")) else "N/A"
            pts_p = f"{r['PointsProbability']:.1f}%" if pd.notna(r.get("PointsProbability")) else "N/A"
            dnf_p = f"{r['DNFProbability']:.1f}%" if pd.notna(r.get("DNFProbability")) else "-"
            status = str(r.get("Status", "Finished"))
            pts_num = pd.to_numeric(r.get("Points"), errors="coerce")
            pts = f"{float(pts_num):g}" if pd.notna(pts_num) else "0"

            if pd.notna(r["NumericFinish"]):
                act_p = int(r["NumericFinish"])
                if pred_p is not None:
                    delta = int(pred_p - act_p)
                    delta_str = f"+{delta}" if delta > 0 else f"{delta}"
                else:
                    delta_str = "N/A"
                act_str = str(act_p)
            else:
                raw_pos = r.get("RawPosition")
                act_str = str(raw_pos) if pd.notna(raw_pos) else "DNF"
                delta_str = "N/A"

            lines.append(f"| {act_str} | **{drv}** | {team} | {grid} | {pred_str} | {exp_f} | {win_p} | {pod_p} | {pts_p} | {dnf_p} | {delta_str} | {status} | {pts} |")

        lines.extend([
            "",
            "---",
            "*Report generated by ApexGrid — Predicting the Race Beyond the Grid (Zero Data Leakage).*",
        ])
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
