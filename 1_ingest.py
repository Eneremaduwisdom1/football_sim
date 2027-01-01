import hashlib
import sqlite3
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

DB_PATH = Path("data/matches.db")

DEFAULT_LEAGUES = {
    "E0": "Premier League",
    "SP1": "La Liga",
    "D1": "Bundesliga",
    "I1": "Serie A",
    "F1": "Ligue 1",
}


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS matches (
            match_id        TEXT PRIMARY KEY,
            season_code     TEXT NOT NULL,
            league_code     TEXT NOT NULL,
            league_name     TEXT NOT NULL,
            match_date      TEXT NOT NULL,
            match_ts        INTEGER NOT NULL,
            home_team       TEXT NOT NULL,
            away_team       TEXT NOT NULL,
            fthg            INTEGER,
            ftag            INTEGER,
            ftr             TEXT,
            hs              INTEGER,
            as_shots        INTEGER,
            hst             INTEGER,
            ast             INTEGER,
            hc              INTEGER,
            ac              INTEGER,
            ingested_at     TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_matches_date ON matches (match_date);
        CREATE INDEX IF NOT EXISTS idx_matches_league_date ON matches (league_code, match_date);
        CREATE INDEX IF NOT EXISTS idx_matches_home_date ON matches (home_team, match_date);
        CREATE INDEX IF NOT EXISTS idx_matches_away_date ON matches (away_team, match_date);

        CREATE TABLE IF NOT EXISTS features (
            match_id            TEXT PRIMARY KEY REFERENCES matches(match_id) ON DELETE CASCADE,
            feature_version     TEXT NOT NULL,
            computed_at         TEXT NOT NULL DEFAULT (datetime('now')),
            cutoff_date         TEXT NOT NULL,
            home_rest_days      REAL,
            away_rest_days      REAL,
            home_gf_ewm5        REAL,
            home_ga_ewm5        REAL,
            away_gf_ewm5        REAL,
            away_ga_ewm5        REAL,
            home_sot_for_ewm5   REAL,
            home_sot_ag_ewm5    REAL,
            away_sot_for_ewm5   REAL,
            away_sot_ag_ewm5    REAL,
            home_hc_ewm5        REAL,
            home_ac_ewm5        REAL,
            away_hc_ewm5        REAL,
            away_ac_ewm5        REAL
        );

        CREATE TABLE IF NOT EXISTS predictions (
            prediction_id       INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id            TEXT NOT NULL REFERENCES matches(match_id) ON DELETE CASCADE,
            model_version       TEXT NOT NULL,
            predicted_at        TEXT NOT NULL,
            exp_home_goals      REAL,
            exp_away_goals      REAL,
            exp_home_corners    REAL,
            exp_away_corners    REAL,
            prob_home           REAL,
            prob_draw           REAL,
            prob_away           REAL,
            prob_over_25_goals  REAL,
            prob_over_95_corn   REAL,
            actual_fthg         INTEGER,
            actual_ftag         INTEGER,
            actual_hc           INTEGER,
            actual_ac           INTEGER,
            brier_1x2           REAL,
            log_loss_1x2        REAL,
            graded_at           TEXT,
            UNIQUE (match_id, model_version)
        );
        """
    )
    conn.commit()


def make_match_id(league_code: str, match_date: str, home_team: str, away_team: str) -> str:
    raw = f"{league_code}|{match_date}|{home_team.strip().lower()}|{away_team.strip().lower()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _safe_int(val) -> Optional[int]:
    if pd.isna(val):
        return None
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return None


def build_season_url(season_code: str, league_code: str) -> str:
    return f"https://www.football-data.co.uk/mmz4281/{season_code}/{league_code}.csv"


def ingest_season_csv(
    conn: sqlite3.Connection,
    season_code: str,
    league_code: str,
    league_name: str,
    csv_source: Optional[str] = None,
) -> int:
    url = csv_source or build_season_url(season_code, league_code)
    df = pd.read_csv(url, encoding="latin1", on_bad_lines="skip")

    required_cols = {"Date", "HomeTeam", "AwayTeam"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Missing required columns in {url}: {required_cols - set(df.columns)}")

    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam"]).copy()
    parsed_dates = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df[parsed_dates.notna()].copy()
    parsed_dates = parsed_dates[parsed_dates.notna()]

    rows = []
    for idx, row in df.iterrows():
        dt = parsed_dates.loc[idx]
        match_date = dt.strftime("%Y-%m-%d")
        match_ts = int(dt.timestamp())
        home_team = str(row["HomeTeam"]).strip()
        away_team = str(row["AwayTeam"]).strip()
        if not home_team or not away_team:
            continue

        match_id = make_match_id(league_code, match_date, home_team, away_team)
        ftr = None if pd.isna(row.get("FTR")) else str(row.get("FTR")).strip()

        rows.append(
            (
                match_id,
                season_code,
                league_code,
                league_name,
                match_date,
                match_ts,
                home_team,
                away_team,
                _safe_int(row.get("FTHG")),
                _safe_int(row.get("FTAG")),
                ftr,
                _safe_int(row.get("HS")),
                _safe_int(row.get("AS")),
                _safe_int(row.get("HST")),
                _safe_int(row.get("AST")),
                _safe_int(row.get("HC")),
                _safe_int(row.get("AC")),
            )
        )

    sql = """
        INSERT INTO matches (
            match_id, season_code, league_code, league_name, match_date, match_ts,
            home_team, away_team, fthg, ftag, ftr, hs, as_shots, hst, ast, hc, ac
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(match_id) DO UPDATE SET
            fthg = COALESCE(excluded.fthg, matches.fthg),
            ftag = COALESCE(excluded.ftag, matches.ftag),
            ftr = COALESCE(excluded.ftr, matches.ftr),
            hs = COALESCE(excluded.hs, matches.hs),
            as_shots = COALESCE(excluded.as_shots, matches.as_shots),
            hst = COALESCE(excluded.hst, matches.hst),
            ast = COALESCE(excluded.ast, matches.ast),
            hc = COALESCE(excluded.hc, matches.hc),
            ac = COALESCE(excluded.ac, matches.ac);
    """
    conn.executemany(sql, rows)
    conn.commit()
    return len(rows)


def ingest_seasons(
    seasons: Iterable[str],
    leagues: dict[str, str] = DEFAULT_LEAGUES,
    db_path: Path = DB_PATH,
) -> None:
    conn = get_connection(db_path)
    try:
        init_schema(conn)
        total = 0
        for season in seasons:
            for code, name in leagues.items():
                try:
                    count = ingest_season_csv(conn, season, code, name)
                    total += count
                    print(f"[OK] {season} {code} ({name}): upserted {count} matches")
                except Exception as exc:
                    print(f"[WARN] {season} {code} ({name}) skipped: {exc}")
        print(f"Done. Total rows processed: {total} -> {db_path}")
    finally:
        conn.close()


if __name__ == "__main__":
    seasons_to_load = ["2223", "2324", "2425", "2526"]
    ingest_seasons(seasons_to_load)