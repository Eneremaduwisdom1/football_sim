import csv
import json
from pathlib import Path
import pandas as pd

MAP_PATH = Path("league_map.json")
STAGE_CSV = Path("data/fixtures_stage.csv")


def stage_folder(folder_name: str, csv_path: Path, season_code: str = "2026-27") -> None:
    league_map = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    if folder_name not in league_map:
        raise KeyError(f"Folder '{folder_name}' not found in league_map.json")

    info = league_map[folder_name]
    df = pd.read_csv(csv_path)

    # Normalize common date/team column names from exported fixture CSVs
    col_map = {c.lower().strip(): c for c in df.columns}
    date_col = col_map.get("match_date") or col_map.get("date")
    home_col = col_map.get("home_team") or col_map.get("home")
    away_col = col_map.get("away_team") or col_map.get("away")
    if not all([date_col, home_col, away_col]):
        raise ValueError(f"Could not find date/home/away columns in {list(df.columns)}")

    staged = pd.DataFrame({
        "match_date": pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d"),
        "league_code": info["code"],
        "league_name": info["name"],
        "home_team": df[home_col].astype(str).str.strip(),
        "away_team": df[away_col].astype(str).str.strip(),
        "season_code": season_code,
    }).dropna().drop_duplicates()

    STAGE_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not STAGE_CSV.exists()
    staged.to_csv(STAGE_CSV, mode="a", index=False, header=write_header, encoding="utf-8")
    print(f"[OK] Appended {len(staged)} rows from {folder_name} -> {STAGE_CSV}")


if __name__ == "__main__":
    import sys
    stage_folder(sys.argv[1], Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "2026-27")