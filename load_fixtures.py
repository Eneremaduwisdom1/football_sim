import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path("data/matches.db")
FIXTURES_CSV = Path("data/fixtures_2026_27.csv")

LEAGUE_NAMES = {
    "E0": "Premier League",
    "SP1": "La Liga",
    "I1": "Serie A",
    "D1": "Bundesliga",
    "F1": "Ligue 1",
}


def infer_season_code(match_date: str) -> str:
    dt = pd.to_datetime(match_date)
    start_year = dt.year if dt.month >= 7 else dt.year - 1
    end_two = str((start_year + 1) % 100).zfill(2)
    return f"{start_year}-{end_two}"


def load_fixtures(csv_path: Path = FIXTURES_CSV, db_path: Path = DB_PATH) -> None:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Save your 2026-27 schedule CSV there first."
        )

    df = pd.read_csv(csv_path)
    required = {"match_date", "league_code", "home_team", "away_team"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    df["match_date"] = pd.to_datetime(df["match_date"]).dt.strftime("%Y-%m-%d")
    df["league_code"] = df["league_code"].astype(str).str.strip().str.upper()
    df["home_team"] = df["home_team"].astype(str).str.strip()
    df["away_team"] = df["away_team"].astype(str).str.strip()

    if "league_name" not in df.columns:
        df["league_name"] = df["league_code"].map(LEAGUE_NAMES).fillna(df["league_code"])
    else:
        df["league_name"] = df["league_name"].fillna("").astype(str).str.strip()
        mask = df["league_name"] == ""
        df.loc[mask, "league_name"] = (
            df.loc[mask, "league_code"].map(LEAGUE_NAMES).fillna(df.loc[mask, "league_code"])
        )

    if "season_code" not in df.columns:
        df["season_code"] = df["match_date"].map(infer_season_code)
    else:
        df["season_code"] = df["season_code"].fillna("").astype(str).str.strip()
        mask = df["season_code"] == ""
        df.loc[mask, "season_code"] = df.loc[mask, "match_date"].map(infer_season_code)

    if "match_ts" not in df.columns:
        df["match_ts"] = (
            pd.to_datetime(df["match_date"], utc=True).astype("int64") // 10**9
        )
    if "match_id" not in df.columns:
        df["match_id"] = (
            df["league_code"]
            + "_"
            + df["match_date"]
            + "_"
            + df["home_team"].str.replace(r"\s+", "_", regex=True)
            + "_"
            + df["away_team"].str.replace(r"\s+", "_", regex=True)
        )

    rows = [
        (
            r.match_id,
            r.season_code,
            r.match_date,
            int(r.match_ts),
            r.league_code,
            r.league_name,
            r.home_team,
            r.away_team,
            None,
            None,
            None,
            None,
        )
        for r in df.itertuples(index=False)
    ]

    conn = sqlite3.connect(db_path)
    try:
        sql = """
            INSERT INTO matches (
                match_id, season_code, match_date, match_ts, league_code, league_name,
                home_team, away_team, fthg, ftag, hc, ac
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(match_id) DO UPDATE SET
                season_code = excluded.season_code,
                match_date = excluded.match_date,
                match_ts = excluded.match_ts,
                league_code = excluded.league_code,
                league_name = excluded.league_name,
                home_team = excluded.home_team,
                away_team = excluded.away_team
            WHERE matches.fthg IS NULL;
        """
        before = conn.total_changes
        with conn:
            conn.executemany(sql, rows)
        print(f"[OK] Processed {len(rows)} fixtures (changed={conn.total_changes - before})")
    finally:
        conn.close()


if __name__ == "__main__":
    load_fixtures()