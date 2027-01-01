import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance

DB_PATH = Path("data/matches.db")
MODELS_DIR = Path("models")

FEATURE_COLS: List[str] = [
    "home_rest_days",
    "away_rest_days",
    "home_matches_played",
    "away_matches_played",
    "home_gf_ewm5",
    "home_ga_ewm5",
    "away_gf_ewm5",
    "away_ga_ewm5",
    "home_sot_for_ewm5",
    "home_sot_ag_ewm5",
    "away_sot_for_ewm5",
    "away_sot_ag_ewm5",
    "home_hc_ewm5",
    "home_ac_ewm5",
    "away_hc_ewm5",
    "away_ac_ewm5",
    "home_gf_roll5",
    "home_ga_roll5",
    "away_gf_roll5",
    "away_ga_roll5",
    "home_gf_roll10",
    "home_ga_roll10",
    "away_gf_roll10",
    "away_ga_roll10",
    "home_sot_for_roll5",
    "home_sot_ag_roll5",
    "away_sot_for_roll5",
    "away_sot_ag_roll5",
    "home_hc_roll5",
    "home_ac_roll5",
    "away_hc_roll5",
    "away_ac_roll5",
    "home_hc_roll10",
    "home_ac_roll10",
    "away_hc_roll10",
    "away_ac_roll10",
    "home_venue_gf_ewm5",
    "home_venue_ga_ewm5",
    "away_venue_gf_ewm5",
    "away_venue_ga_ewm5",
    "home_venue_hc_ewm5",
    "away_venue_ac_ewm5",
]

TARGETS: Dict[str, str] = {
    "home_goals": "fthg",
    "away_goals": "ftag",
    "home_corners": "hc",
    "away_corners": "ac",
}


def load_training_frame(db_path: Path = DB_PATH) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    try:
        cols_sql = ", ".join(f"f.{c}" for c in FEATURE_COLS)
        query = f"""
            SELECT
                m.match_id,
                m.match_date,
                m.match_ts,
                m.season_code,
                m.league_code,
                m.fthg,
                m.ftag,
                m.hc,
                m.ac,
                {cols_sql}
            FROM matches m
            INNER JOIN features f ON f.match_id = m.match_id
            WHERE m.fthg IS NOT NULL
              AND m.ftag IS NOT NULL
              AND m.hc IS NOT NULL
              AND m.ac IS NOT NULL
              AND f.home_matches_played >= 1
              AND f.away_matches_played >= 1
            ORDER BY m.match_date ASC, m.match_ts ASC, m.match_id ASC
        """
        df = pd.read_sql_query(query, conn)
    finally:
        conn.close()
    return df


def _fit_poisson_lgb(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    seed: int,
) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        objective="poisson",
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        min_child_samples=30,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    return model


def train_models(
    db_path: Path = DB_PATH,
    models_dir: Path = MODELS_DIR,
    rolling_seasons: Tuple[str, ...] = ("2223", "2324", "2425", "2526"),
    val_fraction: float = 0.2,
) -> Dict[str, object]:
    df = load_training_frame(db_path)
    if rolling_seasons:
        df = df[df["season_code"].isin(rolling_seasons)].copy()

    if len(df) < 500:
        raise RuntimeError(f"Not enough completed matches to train ({len(df)} rows).")

    # Chronological split (no random shuffling)
    split_idx = int(len(df) * (1.0 - val_fraction))
    train_df = df.iloc[:split_idx].copy()
    val_df = df.iloc[split_idx:].copy()

    X_train = train_df[FEATURE_COLS]
    X_val = val_df[FEATURE_COLS]

    models_dir.mkdir(parents=True, exist_ok=True)
    version = datetime.now(timezone.utc).strftime("lgb_poisson_%Y%m%d_%H%M%S")

    metrics: Dict[str, Dict[str, float]] = {}
    saved_paths: Dict[str, str] = {}

    for idx, (model_key, target_col) in enumerate(TARGETS.items()):
        y_train = train_df[target_col].astype(float)
        y_val = val_df[target_col].astype(float)

        model = _fit_poisson_lgb(X_train, y_train, X_val, y_val, seed=42 + idx)
        preds_val = np.clip(model.predict(X_val), 1e-4, None)

        mae = float(mean_absolute_error(y_val, preds_val))
        deviance = float(mean_poisson_deviance(y_val, preds_val))
        metrics[model_key] = {"val_mae": round(mae, 4), "val_poisson_deviance": round(deviance, 4)}

        out_path = models_dir / f"{model_key}.joblib"
        joblib.dump(model, out_path)
        saved_paths[model_key] = str(out_path)
        print(f"[OK] {model_key:12s} -> val_MAE={mae:.4f}, val_poisson_deviance={deviance:.4f}")

    manifest = {
        "model_version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "rolling_seasons": list(rolling_seasons),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "val_date_range": [str(val_df["match_date"].min()), str(val_df["match_date"].max())],
        "feature_cols": FEATURE_COLS,
        "targets": TARGETS,
        "metrics": metrics,
        "artifacts": saved_paths,
    }
    manifest_path = models_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] Saved {version} manifest to {manifest_path}")
    return manifest


if __name__ == "__main__":
    train_models()