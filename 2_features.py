import sqlite3
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

DB_PATH = Path("data/matches.db")
FEATURE_VERSION = "v1_ewm5_roll5_10"

EXTRA_FEATURE_COLUMNS: Dict[str, str] = {
    "home_gf_roll5": "REAL",
    "home_ga_roll5": "REAL",
    "away_gf_roll5": "REAL",
    "away_ga_roll5": "REAL",
    "home_gf_roll10": "REAL",
    "home_ga_roll10": "REAL",
    "away_gf_roll10": "REAL",
    "away_ga_roll10": "REAL",
    "home_sot_for_roll5": "REAL",
    "home_sot_ag_roll5": "REAL",
    "away_sot_for_roll5": "REAL",
    "away_sot_ag_roll5": "REAL",
    "home_hc_roll5": "REAL",
    "home_ac_roll5": "REAL",
    "away_hc_roll5": "REAL",
    "away_ac_roll5": "REAL",
    "home_hc_roll10": "REAL",
    "home_ac_roll10": "REAL",
    "away_hc_roll10": "REAL",
    "away_ac_roll10": "REAL",
    "home_venue_gf_ewm5": "REAL",
    "home_venue_ga_ewm5": "REAL",
    "away_venue_gf_ewm5": "REAL",
    "away_venue_ga_ewm5": "REAL",
    "home_venue_hc_ewm5": "REAL",
    "away_venue_ac_ewm5": "REAL",
    "home_matches_played": "INTEGER",
    "away_matches_played": "INTEGER",
}


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def ensure_feature_columns(conn: sqlite3.Connection) -> None:
    existing = {
        row[1] for row in conn.execute("PRAGMA table_info(features);").fetchall()
    }
    for col, col_type in EXTRA_FEATURE_COLUMNS.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE features ADD COLUMN {col} {col_type};")
    conn.commit()


def _build_team_history(matches: pd.DataFrame) -> pd.DataFrame:
    """Convert match rows into team-perspective chronological records."""
    home_df = pd.DataFrame(
        {
            "match_id": matches["match_id"],
            "match_date": matches["match_date"],
            "match_ts": matches["match_ts"],
            "team": matches["home_team"],
            "is_home": 1,
            "gf": matches["fthg"],
            "ga": matches["ftag"],
            "sot_for": matches["hst"],
            "sot_ag": matches["ast"],
            "c_for": matches["hc"],
            "c_ag": matches["ac"],
        }
    )
    away_df = pd.DataFrame(
        {
            "match_id": matches["match_id"],
            "match_date": matches["match_date"],
            "match_ts": matches["match_ts"],
            "team": matches["away_team"],
            "is_home": 0,
            "gf": matches["ftag"],
            "ga": matches["fthg"],
            "sot_for": matches["ast"],
            "sot_ag": matches["hst"],
            "c_for": matches["ac"],
            "c_ag": matches["hc"],
        }
    )

    team_df = pd.concat([home_df, away_df], ignore_index=True)
    team_df["dt"] = pd.to_datetime(team_df["match_date"], format="%Y-%m-%d")
    team_df = team_df.sort_values(["team", "dt", "match_ts", "match_id"]).reset_index(drop=True)

    grp = team_df.groupby("team", sort=False)

    # Strictly pre-match history via shift(1)
    prev_dt = grp["dt"].shift(1)
    team_df["rest_days"] = (team_df["dt"] - prev_dt).dt.total_seconds() / 86400.0
    team_df["matches_played"] = grp.cumcount()

    for col, out_prefix in [
        ("gf", "gf"),
        ("ga", "ga"),
        ("sot_for", "sot_for"),
        ("sot_ag", "sot_ag"),
        ("c_for", "c_for"),
        ("c_ag", "c_ag"),
    ]:
        shifted = grp[col].shift(1)
        team_df[f"{out_prefix}_ewm5"] = (
            shifted.groupby(team_df["team"], sort=False)
            .ewm(span=5, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
        team_df[f"{out_prefix}_roll5"] = (
            shifted.groupby(team_df["team"], sort=False)
            .rolling(window=5, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
        team_df[f"{out_prefix}_roll10"] = (
            shifted.groupby(team_df["team"], sort=False)
            .rolling(window=10, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )

    # Venue-specific (home-only / away-only) strictly pre-match EWM(5)
    venue_grp = team_df.groupby(["team", "is_home"], sort=False)
    for col, out_col in [
        ("gf", "venue_gf_ewm5"),
        ("ga", "venue_ga_ewm5"),
        ("c_for", "venue_c_for_ewm5"),
    ]:
        shifted_v = venue_grp[col].shift(1)
        team_df[out_col] = (
            shifted_v.groupby([team_df["team"], team_df["is_home"]], sort=False)
            .ewm(span=5, min_periods=1)
            .mean()
            .reset_index(level=[0, 1], drop=True)
        )

    return team_df


def compute_features(db_path: Path = DB_PATH, feature_version: str = FEATURE_VERSION) -> int:
    conn = get_connection(db_path)
    try:
        ensure_feature_columns(conn)

        matches = pd.read_sql_query(
            """
            SELECT
                match_id, match_date, match_ts, home_team, away_team,
                fthg, ftag, hst, ast, hc, ac
            FROM matches
            ORDER BY match_date ASC, match_ts ASC, match_id ASC
            """,
            conn,
        )
        if matches.empty:
            print("No matches found in database.")
            return 0

        team_df = _build_team_history(matches)

        keep_cols = [
            "match_id",
            "rest_days",
            "matches_played",
            "gf_ewm5",
            "ga_ewm5",
            "gf_roll5",
            "ga_roll5",
            "gf_roll10",
            "ga_roll10",
            "sot_for_ewm5",
            "sot_ag_ewm5",
            "sot_for_roll5",
            "sot_ag_roll5",
            "c_for_ewm5",
            "c_ag_ewm5",
            "c_for_roll5",
            "c_ag_roll5",
            "c_for_roll10",
            "c_ag_roll10",
            "venue_gf_ewm5",
            "venue_ga_ewm5",
            "venue_c_for_ewm5",
        ]

        home_feats = team_df[team_df["is_home"] == 1][keep_cols].rename(
            columns={c: f"home_{c}" for c in keep_cols if c != "match_id"}
        )
        away_feats = team_df[team_df["is_home"] == 0][keep_cols].rename(
            columns={c: f"away_{c}" for c in keep_cols if c != "match_id"}
        )

        feat_df = (
            matches[["match_id", "match_date"]]
            .merge(home_feats, on="match_id", how="left")
            .merge(away_feats, on="match_id", how="left")
        )
        feat_df["feature_version"] = feature_version
        feat_df["cutoff_date"] = feat_df["match_date"]

        # Map team corner-for/against into match-level home/away corner perspective
        # For home team: c_for_ewm5 = home corners won (hc), c_ag_ewm5 = corners conceded (ac)
        # For away team: c_for_ewm5 = away corners won (ac), c_ag_ewm5 = corners conceded (hc)
        rows = []
        for r in feat_df.itertuples(index=False):
            def _num(v):
                return None if pd.isna(v) else float(v)

            def _int(v):
                return None if pd.isna(v) else int(v)

            rows.append(
                (
                    r.match_id,
                    r.feature_version,
                    r.cutoff_date,
                    _num(r.home_rest_days),
                    _num(r.away_rest_days),
                    _num(r.home_gf_ewm5),
                    _num(r.home_ga_ewm5),
                    _num(r.away_gf_ewm5),
                    _num(r.away_ga_ewm5),
                    _num(r.home_sot_for_ewm5),
                    _num(r.home_sot_ag_ewm5),
                    _num(r.away_sot_for_ewm5),
                    _num(r.away_sot_ag_ewm5),
                    _num(r.home_c_for_ewm5),
                    _num(r.home_c_ag_ewm5),
                    _num(r.away_c_for_ewm5),
                    _num(r.away_c_ag_ewm5),
                    _num(r.home_gf_roll5),
                    _num(r.home_ga_roll5),
                    _num(r.away_gf_roll5),
                    _num(r.away_ga_roll5),
                    _num(r.home_gf_roll10),
                    _num(r.home_ga_roll10),
                    _num(r.away_gf_roll10),
                    _num(r.away_ga_roll10),
                    _num(r.home_sot_for_roll5),
                    _num(r.home_sot_ag_roll5),
                    _num(r.away_sot_for_roll5),
                    _num(r.away_sot_ag_roll5),
                    _num(r.home_c_for_roll5),
                    _num(r.home_c_ag_roll5),
                    _num(r.away_c_for_roll5),
                    _num(r.away_c_ag_roll5),
                    _num(r.home_c_for_roll10),
                    _num(r.home_c_ag_roll10),
                    _num(r.away_c_for_roll10),
                    _num(r.away_c_ag_roll10),
                    _num(r.home_venue_gf_ewm5),
                    _num(r.home_venue_ga_ewm5),
                    _num(r.away_venue_gf_ewm5),
                    _num(r.away_venue_ga_ewm5),
                    _num(r.home_venue_c_for_ewm5),
                    _num(r.away_venue_c_for_ewm5),
                    _int(r.home_matches_played),
                    _int(r.away_matches_played),
                )
            )

        sql = """
            INSERT INTO features (
                match_id, feature_version, cutoff_date,
                home_rest_days, away_rest_days,
                home_gf_ewm5, home_ga_ewm5, away_gf_ewm5, away_ga_ewm5,
                home_sot_for_ewm5, home_sot_ag_ewm5, away_sot_for_ewm5, away_sot_ag_ewm5,
                home_hc_ewm5, home_ac_ewm5, away_hc_ewm5, away_ac_ewm5,
                home_gf_roll5, home_ga_roll5, away_gf_roll5, away_ga_roll5,
                home_gf_roll10, home_ga_roll10, away_gf_roll10, away_ga_roll10,
                home_sot_for_roll5, home_sot_ag_roll5, away_sot_for_roll5, away_sot_ag_roll5,
                home_hc_roll5, home_ac_roll5, away_hc_roll5, away_ac_roll5,
                home_hc_roll10, home_ac_roll10, away_hc_roll10, away_ac_roll10,
                home_venue_gf_ewm5, home_venue_ga_ewm5,
                away_venue_gf_ewm5, away_venue_ga_ewm5,
                home_venue_hc_ewm5, away_venue_ac_ewm5,
                home_matches_played, away_matches_played
            ) VALUES (
                ?, ?, ?,
                ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?,
                ?, ?,
                ?, ?,
                ?, ?
            )
            ON CONFLICT(match_id) DO UPDATE SET
                feature_version = excluded.feature_version,
                computed_at = datetime('now'),
                cutoff_date = excluded.cutoff_date,
                home_rest_days = excluded.home_rest_days,
                away_rest_days = excluded.away_rest_days,
                home_gf_ewm5 = excluded.home_gf_ewm5,
                home_ga_ewm5 = excluded.home_ga_ewm5,
                away_gf_ewm5 = excluded.away_gf_ewm5,
                away_ga_ewm5 = excluded.away_ga_ewm5,
                home_sot_for_ewm5 = excluded.home_sot_for_ewm5,
                home_sot_ag_ewm5 = excluded.home_sot_ag_ewm5,
                away_sot_for_ewm5 = excluded.away_sot_for_ewm5,
                away_sot_ag_ewm5 = excluded.away_sot_ag_ewm5,
                home_hc_ewm5 = excluded.home_hc_ewm5,
                home_ac_ewm5 = excluded.home_ac_ewm5,
                away_hc_ewm5 = excluded.away_hc_ewm5,
                away_ac_ewm5 = excluded.away_ac_ewm5,
                home_gf_roll5 = excluded.home_gf_roll5,
                home_ga_roll5 = excluded.home_ga_roll5,
                away_gf_roll5 = excluded.away_gf_roll5,
                away_ga_roll5 = excluded.away_ga_roll5,
                home_gf_roll10 = excluded.home_gf_roll10,
                home_ga_roll10 = excluded.home_ga_roll10,
                away_gf_roll10 = excluded.away_gf_roll10,
                away_ga_roll10 = excluded.away_ga_roll10,
                home_sot_for_roll5 = excluded.home_sot_for_roll5,
                home_sot_ag_roll5 = excluded.home_sot_ag_roll5,
                away_sot_for_roll5 = excluded.away_sot_for_roll5,
                away_sot_ag_roll5 = excluded.away_sot_ag_roll5,
                home_hc_roll5 = excluded.home_hc_roll5,
                home_ac_roll5 = excluded.home_ac_roll5,
                away_hc_roll5 = excluded.away_hc_roll5,
                away_ac_roll5 = excluded.away_ac_roll5,
                home_hc_roll10 = excluded.home_hc_roll10,
                home_ac_roll10 = excluded.home_ac_roll10,
                away_hc_roll10 = excluded.away_hc_roll10,
                away_ac_roll10 = excluded.away_ac_roll10,
                home_venue_gf_ewm5 = excluded.home_venue_gf_ewm5,
                home_venue_ga_ewm5 = excluded.home_venue_ga_ewm5,
                away_venue_gf_ewm5 = excluded.away_venue_gf_ewm5,
                away_venue_ga_ewm5 = excluded.away_venue_ga_ewm5,
                home_venue_hc_ewm5 = excluded.home_venue_hc_ewm5,
                away_venue_ac_ewm5 = excluded.away_venue_ac_ewm5,
                home_matches_played = excluded.home_matches_played,
                away_matches_played = excluded.away_matches_played;
        """
        conn.executemany(sql, rows)
        conn.commit()
        print(f"[OK] Computed and upserted features for {len(rows)} matches ({feature_version}).")
        return len(rows)
    finally:
        conn.close()


if __name__ == "__main__":
    compute_features()