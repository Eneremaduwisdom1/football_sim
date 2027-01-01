import argparse
import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Season defaults (update these at rollover, or pass CLI flags)
SEASON_ID = "2026-27"
SEASON_START_DATE = "2027-01-02"  # Saturday kickoff
SEASON_END_DATE = "2027-06-30"    # End-of-season cutoff

DB_PATH = Path("data/matches.db")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
JSON_MODEL_PATH = MODELS_DIR / "poisson_rates.json"
MANIFEST_PATH = MODELS_DIR / "manifest.json"

DEFAULT_CORNER_ALPHA = 0.12
MIN_DISPERSION_SAMPLES = 50


def _predict_rates_from_json(df: pd.DataFrame, artifact: Dict[str, Any]) -> Dict[str, np.ndarray]:
    feature_cols: List[str] = artifact["feature_cols"]
    means = np.asarray(artifact["scaler_means"], dtype=np.float64)
    stds = np.asarray(artifact["scaler_stds"], dtype=np.float64)
    stds = np.where((stds < 1e-8) | np.isnan(stds), 1.0, stds)

    X_raw = df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    X_imp = np.where(np.isnan(X_raw), means, X_raw)
    X_scaled = np.clip((X_imp - means) / stds, -5.0, 5.0)
    X_design = np.column_stack([np.ones(len(X_scaled)), X_scaled])

    rates: Dict[str, np.ndarray] = {}
    for key in ("home_goals", "away_goals", "home_corners", "away_corners"):
        w = np.asarray(artifact["weights"][key], dtype=np.float64)
        rates[key] = np.clip(np.exp(np.clip(X_design @ w, -10.0, 10.0)), 1e-4, 25.0)
    return rates


def _predict_rates_from_joblib(df: pd.DataFrame, manifest: Dict[str, Any]) -> Dict[str, np.ndarray]:
    import joblib  # Only imported if LightGBM artifacts are present

    feature_cols: List[str] = manifest["feature_cols"]
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")

    rates: Dict[str, np.ndarray] = {}
    for key in ("home_goals", "away_goals", "home_corners", "away_corners"):
        model = joblib.load(manifest["artifacts"][key])
        preds = np.asarray(model.predict(X), dtype=np.float64)
        rates[key] = np.clip(preds, 1e-4, 25.0)
    return rates


def load_model_bundle(models_dir: Path = MODELS_DIR) -> Tuple[str, Dict[str, Any]]:
    json_path = models_dir / "poisson_rates.json"
    manifest_path = models_dir / "manifest.json"

    if json_path.exists():
        artifact = json.loads(json_path.read_text(encoding="utf-8"))
        return "json_glm", artifact
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return "joblib_lgb", manifest
    raise FileNotFoundError(
        f"No trained model found in {models_dir}. Run 3_train_stdlib.py or 3_train.py first."
    )


def _mom_alpha(series: pd.Series, fallback: float = DEFAULT_CORNER_ALPHA) -> float:
    """Method-of-moments Negative Binomial dispersion alpha: Var = mu + alpha * mu^2."""
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if len(vals) < MIN_DISPERSION_SAMPLES:
        return fallback
    mean = float(np.mean(vals))
    var = float(np.var(vals, ddof=1))
    if mean <= 1e-6:
        return fallback
    alpha = (var - mean) / (mean * mean)
    return float(np.clip(alpha, 0.0, 1.5))


def estimate_corner_dispersion(
    conn: sqlite3.Connection,
    league_code: Optional[str] = None,
) -> Dict[str, float]:
    """Estimate empirical corner overdispersion from historical SQLite matches."""
    sql = """
        SELECT hc, ac
        FROM matches
        WHERE hc IS NOT NULL AND ac IS NOT NULL
    """
    params: List[Any] = []
    if league_code:
        sql += " AND league_code = ?"
        params.append(league_code)

    hist = pd.read_sql_query(sql, conn, params=params)
    if len(hist) < MIN_DISPERSION_SAMPLES and league_code:
        hist = pd.read_sql_query(
            "SELECT hc, ac FROM matches WHERE hc IS NOT NULL AND ac IS NOT NULL",
            conn,
        )

    alpha_home = _mom_alpha(hist["hc"])
    alpha_away = _mom_alpha(hist["ac"])
    alpha_total = _mom_alpha(hist["hc"] + hist["ac"])

    return {
        "samples": int(len(hist)),
        "home_alpha": float(np.clip(0.7 * alpha_home + 0.3 * alpha_total, 0.0, 1.5)),
        "away_alpha": float(np.clip(0.7 * alpha_away + 0.3 * alpha_total, 0.0, 1.5)),
        "total_alpha": alpha_total,
    }


def sample_negbin_poisson(
    rng: np.random.Generator,
    lam: np.ndarray,
    alpha: float,
    size: Tuple[int, int],
) -> np.ndarray:
    """Gamma-Poisson (Negative Binomial) mixture draws per match."""
    if alpha <= 1e-6:
        return rng.poisson(lam=lam[:, None], size=size)
    shape = 1.0 / alpha
    scale = lam[:, None] * alpha
    gamma_draws = rng.gamma(shape=shape, scale=scale, size=size)
    return rng.poisson(lam=np.clip(gamma_draws, 1e-6, 100.0))


def simulate_match_batch(
    lam_hg: np.ndarray,
    lam_ag: np.ndarray,
    lam_hc: np.ndarray,
    lam_ac: np.ndarray,
    home_corner_alpha: float = DEFAULT_CORNER_ALPHA,
    away_corner_alpha: float = DEFAULT_CORNER_ALPHA,
    n_sims: int = 10_000,
    seed: int = 2026,
) -> Dict[str, np.ndarray]:
    """Run vectorized Monte Carlo draws: Poisson goals, Negative Binomial corners."""
    rng = np.random.default_rng(seed)
    n_matches = len(lam_hg)
    shape = (n_matches, n_sims)

    hg = rng.poisson(lam=lam_hg[:, None], size=shape)
    ag = rng.poisson(lam=lam_ag[:, None], size=shape)
    hc = sample_negbin_poisson(rng, lam_hc, home_corner_alpha, shape)
    ac = sample_negbin_poisson(rng, lam_ac, away_corner_alpha, shape)

    return {
        "prob_home": np.mean(hg > ag, axis=1),
        "prob_draw": np.mean(hg == ag, axis=1),
        "prob_away": np.mean(hg < ag, axis=1),
        "prob_over_25_goals": np.mean((hg + ag) > 2.5, axis=1),
        "prob_btts": np.mean((hg > 0) & (ag > 0), axis=1),
        "prob_over_95_corn": np.mean((hc + ac) > 9.5, axis=1),
    }


def fetch_matches_to_simulate(
    conn: sqlite3.Connection,
    feature_cols: List[str],
    limit: Optional[int] = 25,
    include_ungraded_recent: bool = True,
    league_code: Optional[str] = None,
    mode: str = "remaining_season",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    cols_sql = ", ".join(f"f.{c}" for c in feature_cols)
    where_clauses = ["f.home_matches_played >= 1", "f.away_matches_played >= 1"]
    params: List[Any] = []

    if league_code:
        where_clauses.append("m.league_code = ?")
        params.append(league_code)

    if mode == "remaining_season":
        if start_date:
            where_clauses.append("m.match_date >= ?")
            params.append(start_date)
        if end_date:
            where_clauses.append("m.match_date <= ?")
            params.append(end_date)
        order_sql = "ORDER BY m.match_date ASC, m.match_ts ASC, m.match_id ASC"
    elif mode == "ungraded":
        where_clauses.append("m.fthg IS NULL")
        order_sql = "ORDER BY m.match_date ASC, m.match_ts ASC, m.match_id ASC"
    else:
        if not include_ungraded_recent:
            where_clauses.append("m.fthg IS NULL")
        order_sql = "ORDER BY m.match_date DESC, m.match_ts DESC, m.match_id DESC"

    where_sql = " AND ".join(where_clauses)
    limit_sql = ""
    if limit is not None and mode != "remaining_season":
        limit_sql = " LIMIT ?"
        params.append(limit)

    query = f"""
        SELECT
            m.match_id,
            m.match_date,
            m.league_code,
            m.home_team,
            m.away_team,
            m.fthg,
            m.ftag,
            m.hc,
            m.ac,
            {cols_sql}
        FROM matches m
        INNER JOIN features f ON f.match_id = m.match_id
        WHERE {where_sql}
        {order_sql}
        {limit_sql}
    """
    df = pd.read_sql_query(query, conn, params=params)
    return df.reset_index(drop=True) if mode != "recent" else df.iloc[::-1].reset_index(drop=True)


def save_predictions(
    conn: sqlite3.Connection,
    df: pd.DataFrame,
    rates: Dict[str, np.ndarray],
    sims: Dict[str, np.ndarray],
    model_version: str,
) -> int:
    predicted_at = datetime.now(timezone.utc).isoformat()
    rows = []

    for i, r in enumerate(df.itertuples(index=False)):
        rows.append(
            (
                r.match_id,
                model_version,
                predicted_at,
                float(rates["home_goals"][i]),
                float(rates["away_goals"][i]),
                float(rates["home_corners"][i]),
                float(rates["away_corners"][i]),
                float(sims["prob_home"][i]),
                float(sims["prob_draw"][i]),
                float(sims["prob_away"][i]),
                float(sims["prob_over_25_goals"][i]),
                float(sims["prob_over_95_corn"][i]),
                None if pd.isna(r.fthg) else int(r.fthg),
                None if pd.isna(r.ftag) else int(r.ftag),
                None if pd.isna(r.hc) else int(r.hc),
                None if pd.isna(r.ac) else int(r.ac),
            )
        )

    sql = """
        INSERT INTO predictions (
            match_id, model_version, predicted_at,
            exp_home_goals, exp_away_goals, exp_home_corners, exp_away_corners,
            prob_home, prob_draw, prob_away, prob_over_25_goals, prob_over_95_corn,
            actual_fthg, actual_ftag, actual_hc, actual_ac
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(match_id, model_version) DO UPDATE SET
            predicted_at = excluded.predicted_at,
            exp_home_goals = excluded.exp_home_goals,
            exp_away_goals = excluded.exp_away_goals,
            exp_home_corners = excluded.exp_home_corners,
            exp_away_corners = excluded.exp_away_corners,
            prob_home = excluded.prob_home,
            prob_draw = excluded.prob_draw,
            prob_away = excluded.prob_away,
            prob_over_25_goals = excluded.prob_over_25_goals,
            prob_over_95_corn = excluded.prob_over_95_corn,
            actual_fthg = COALESCE(excluded.actual_fthg, predictions.actual_fthg),
            actual_ftag = COALESCE(excluded.actual_ftag, predictions.actual_ftag),
            actual_hc = COALESCE(excluded.actual_hc, predictions.actual_hc),
            actual_ac = COALESCE(excluded.actual_ac, predictions.actual_ac);
    """
    conn.executemany(sql, rows)
    conn.commit()
    return len(rows)


def archive_season_snapshot(
    db_path: Path,
    reports_dir: Path,
    season_id: str,
    start_date: str,
    end_date: str,
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = season_id.replace("-", "_")

    db_backup = reports_dir / f"matches_{slug}_{stamp}.db"
    shutil.copy2(db_path, db_backup)

    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(
            """
            SELECT p.*, m.match_date, m.league_code, m.home_team, m.away_team
            FROM predictions p
            JOIN matches m ON m.match_id = p.match_id
            WHERE m.match_date BETWEEN ? AND ?
            ORDER BY m.match_date ASC, p.match_id ASC
            """,
            conn,
            params=[start_date, end_date],
        )
    finally:
        conn.close()

    csv_path = reports_dir / f"predictions_{slug}_{stamp}.csv"
    df.to_csv(csv_path, index=False)
    print(f"[OK] Archived DB -> {db_backup}")
    print(f"[OK] Exported {len(df)} season rows -> {csv_path}")


def run_simulation(
    db_path: Path = DB_PATH,
    models_dir: Path = MODELS_DIR,
    n_sims: int = 10_000,
    limit: Optional[int] = None,
    league_code: Optional[str] = None,
    mode: str = "remaining_season",
    start_date: str = SEASON_START_DATE,
    end_date: str = SEASON_END_DATE,
    season_id: str = SEASON_ID,
) -> None:
    backend, bundle = load_model_bundle(models_dir)
    base_version = bundle["model_version"]
    suffix = f"_{season_id.replace('-', '')}_nb"
    model_version = base_version if base_version.endswith("_nb") else f"{base_version}{suffix}"
    feature_cols = bundle["feature_cols"]

    conn = sqlite3.connect(db_path)
    try:
        disp = estimate_corner_dispersion(conn, league_code=league_code)
        df = fetch_matches_to_simulate(
            conn,
            feature_cols=feature_cols,
            limit=limit,
            include_ungraded_recent=True,
            league_code=league_code,
            mode=mode,
            start_date=start_date,
            end_date=end_date,
        )
        if df.empty:
            print(f"No matches eligible for mode='{mode}' ({start_date} to {end_date}).")
            return

        if backend == "json_glm":
            rates = _predict_rates_from_json(df, bundle)
        else:
            rates = _predict_rates_from_joblib(df, bundle)

        sims = simulate_match_batch(
            lam_hg=rates["home_goals"],
            lam_ag=rates["away_goals"],
            lam_hc=rates["home_corners"],
            lam_ac=rates["away_corners"],
            home_corner_alpha=disp["home_alpha"],
            away_corner_alpha=disp["away_alpha"],
            n_sims=n_sims,
        )

        saved = save_predictions(conn, df, rates, sims, model_version)

        print(
            f"[OK] Backend={backend} | Version={model_version} | Mode={mode} | "
            f"Window={start_date}..{end_date} | Saved={saved} | "
            f"alpha_h={disp['home_alpha']:.3f} alpha_a={disp['away_alpha']:.3f} "
            f"alpha_tot={disp['total_alpha']:.3f} (n={disp['samples']})\n"
        )
        print(f"{'Date':<10} {'Lg':<3} {'Match':<36} {'xG':<9} {'xC':<9} {'1/X/2':<14} {'O2.5':<6} {'C9.5':<6}")
        print("-" * 102)
        for i, r in enumerate(df.itertuples(index=False)):
            fixture = f"{r.home_team} vs {r.away_team}"[:36]
            xg = f"{rates['home_goals'][i]:.2f}-{rates['away_goals'][i]:.2f}"
            xc = f"{rates['home_corners'][i]:.1f}-{rates['away_corners'][i]:.1f}"
            p1x2 = f"{sims['prob_home'][i]*100:4.0f}/{sims['prob_draw'][i]*100:4.0f}/{sims['prob_away'][i]*100:4.0f}"
            o25 = f"{sims['prob_over_25_goals'][i]*100:4.0f}%"
            c95 = f"{sims['prob_over_95_corn'][i]*100:4.0f}%"
            print(f"{r.match_date:<10} {r.league_code:<3} {fixture:<36} {xg:<9} {xc:<9} {p1x2:<14} {o25:<6} {c95:<6}")
    finally:
        conn.close()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Simulate football matches from SQLite.")
    p.add_argument("--mode", choices=["recent", "remaining_season", "ungraded"], default="remaining_season")
    p.add_argument("--start-date", default=SEASON_START_DATE)
    p.add_argument("--end-date", default=SEASON_END_DATE)
    p.add_argument("--season-id", default=SEASON_ID)
    p.add_argument("--league", default=None)
    p.add_argument("--sims", type=int, default=10_000)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--archive-season",
        action="store_true",
        help="Backup DB and export CSV for the configured season window before rollover.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.archive_season:
        archive_season_snapshot(
            db_path=DB_PATH,
            reports_dir=REPORTS_DIR,
            season_id=args.season_id,
            start_date=args.start_date,
            end_date=args.end_date,
        )
    else:
        run_simulation(
            n_sims=args.sims,
            limit=args.limit,
            league_code=args.league,
            mode=args.mode,
            start_date=args.start_date,
            end_date=args.end_date,
            season_id=args.season_id,
        )