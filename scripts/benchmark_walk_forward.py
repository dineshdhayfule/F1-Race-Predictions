"""Reproducible chronological walk-forward benchmark for XGBRanker vs XGBRegressor and blending weights."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, List
 
import numpy as np

from apexgrid.data.data_loader import DataLoader
from apexgrid.features.build_features import FeatureEngineer, get_effective_feature_columns
from apexgrid.models.evaluate import ModelEvaluator
from apexgrid.utils.paths import resolve_config_file


def _load_2026_training_features(root_dir: Path, model_config: Dict[str, Any], stage: str):
    loader = DataLoader(root_dir=root_dir)
    season_dir = loader.raw_data_dir / "season" / "2026"
    rounds = sorted({
        int(p.name.split("_round_")[1].split("_")[0])
        for p in season_dir.glob("2026_round_*_race.csv")
        if "_sprint_" not in p.name
    })
    rounds = [r for r in rounds if r <= 24]
    races_df, qualis_df = loader.load_season_rounds(2026, rounds)
    sessions_by_round = loader.load_all_practice_sessions(2026, rounds)
    fe = FeatureEngineer(
        ewma_alpha=model_config.get("ewma_alpha", 0.3),
        capabilities=model_config.get("capabilities", {}),
        root_dir=root_dir,
    )
    train_df = fe.build_training_dataset(
        races_df=races_df,
        qualis_df=qualis_df,
        practice_sessions_by_round=sessions_by_round,
        train_rounds=rounds,
        stage=stage,
    )
    eff_features = get_effective_feature_columns(model_config["features"], stage)
    return train_df, eff_features


def run_benchmark(root_dir: Path) -> List[Dict[str, Any]]:
    os.environ.setdefault("APEXGRID_RF_N_JOBS", "1")
    base_cfg = json.loads(resolve_config_file("model_config.json", root_dir).read_text(encoding="utf-8"))
    results: List[Dict[str, Any]] = []

    for stage in ("pre_fp1", "after_qualifying"):
        train_df, eff_features = _load_2026_training_features(root_dir, base_cfg, stage)
        scenarios = [
            ("XGBRegressor (baseline)", False, True, None),
            ("XGBRanker (rank:ndcg)", True, True, None),
            ("XGBRegressor (no circuit_aware)", False, False, None),
            ("XGBRegressor (25/25/50)", False, True, {"rf_weight": 0.25, "xgb_weight": 0.25, "ridge_weight": 0.50}),
        ]
        for label, use_ranker, circuit_aware, override_weights in scenarios:
            cfg = copy.deepcopy(base_cfg)
            cfg["models"]["xgboost"]["use_ranker"] = use_ranker
            cfg["blending"]["circuit_aware"] = circuit_aware
            if override_weights is not None:
                cfg["model_selection"]["promoted_ensemble"] = override_weights
                cfg["model_selection"].setdefault("stage_weights", {})[stage] = override_weights

            evaluator = ModelEvaluator(cfg, root_dir=root_dir)
            wf = evaluator.evaluate_walk_forward(train_df, stage=stage, feature_cols=eff_features)
            comps = wf.get("ensemble_comparisons", [])
            multi_row = next((c for c in comps if "Multi-Model" in c.get("model_name", "")), comps[-1] if comps else {})
            xgb_row = next((c for c in comps if "100% XGB" in c.get("model_name", "")), {})

            brier = None
            rps = None
            if stage == "after_qualifying" and label in ("XGBRegressor (baseline)", "XGBRanker (rank:ndcg)"):
                cal_cfg = copy.deepcopy(cfg)
                cal_cfg.setdefault("monte_carlo", {})["default_simulations"] = 2000
                cal = ModelEvaluator(cal_cfg, root_dir=root_dir).evaluate_probabilistic_calibration(
                    train_df, stage=stage, feature_cols=eff_features, n_simulations=2000
                )
                brier = cal.get("podium_brier_score")
                rps = cal.get("mean_rps")

            results.append({
                "stage": stage,
                "scenario": label,
                "rounds": len(wf.get("validation_rounds", [])),
                "multi_mae": wf.get("multi_mae"),
                "best_mae": wf.get("best_mae"),
                "xgb_mae": xgb_row.get("mae", wf.get("xgb_mae")),
                "spearman": multi_row.get("spearman"),
                "pairwise": multi_row.get("pairwise_accuracy"),
                "brier": brier,
                "rps": rps,
                "circuit_breakdown": wf.get("circuit_type_breakdown", {}),
            })
    return results


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    rows = run_benchmark(root)
    print(f"{'Stage':<18} {'Scenario':<32} {'MultiMAE':>8} {'BestMAE':>8} {'XgbMAE':>7} {'Spear':>6} {'Pair':>6} {'Brier':>7} {'RPS':>7}")
    print("-" * 106)
    for r in rows:
        fmt = lambda v, d=3: f"{v:.{d}f}" if isinstance(v, (int, float)) and np.isfinite(v) else "N/A"
        print(
            f"{r['stage']:<18} {r['scenario']:<32} "
            f"{fmt(r['multi_mae']):>8} {fmt(r['best_mae']):>8} {fmt(r['xgb_mae']):>7} "
            f"{fmt(r['spearman']):>6} {fmt(r['pairwise']):>6} {fmt(r['brier'], 4):>7} {fmt(r['rps'], 4):>7}"
        )
