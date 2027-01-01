import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

DB_PATH = Path("data/matches.db")

EXTRA_EVAL_COLUMNS: Dict[str, str] = {
    "brier_o25_goals": "REAL",
    "log_loss_o25_goals": "REAL",
    "brier_o95_corn": "REAL",
    "log_loss_o95_corn": "REAL",
}


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def ensure_eval_columns(conn: sqlite3.Connection) -> None:
    existing = {
        row[1] for row in conn.execute("PRAGMA table_info(predictions);").fetchall()
    }
    for col, col_type in EXTRA_EVAL_COLUMNS.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE predictions ADD COLUMN {col} {col_type};")
    conn.commit()


def _clip_prob(p: float, eps: float = 1e-6) -> float:
    return min(max(float(p), eps), 1.0 - eps)


def _binary_brier(p: float, y: int) -> float:
    return (p - y) ** 2


def _binary_log_loss(p: float, y: int, eps: float = 1e-6) -> float:
    p_c = _clip_prob(p, eps)
    return -(y * math.log(p_c) + (1 - y) * math.log(1.0 - p_c))


def _multiclass_1x2_metrics(
    p_h: float, p_d: float, p_a: float, fthg: int, ftag: int
) -> tuple[float, float]:
    # Normalize in case of tiny Monte Carlo rounding drift
    total = p_h + p_d + p_a
    if total <= 0:
        p_h = p_d = p_a = 1.0 / 3.0
    else:
        p_h, p_d, p_a = p_h / total, p_d / total, p_a / total

    if fthg > ftag:
        y = (1, 0, 0)
        p_true = p_h
    elif fthg == ftag:
        y = (0, 1, 0)
        p_true = p_d
    else:
        y = (0, 0, 1)
        p_true = p_a

    # Sum of squared errors across the 3 classes (range: 0 = perfect, 2 = worst)
    brier = (p_h - y[0]) ** 2 + (p_d - y[1]) ** 2 + (p_a - y[2]) ** 2
    log_loss = -math.log(_clip_prob(p_true))
    return brier, log_loss


def evaluate_predictions(db_path: Path = DB_PATH) -> None:
    conn = get_connection(db_path)
    try:
        ensure_eval_columns(conn)

        query = """
            SELECT
                p.prediction_id,
                p.model_version,
                p.prob_home,
                p.prob_draw,
                p.prob_away,
                p.prob_over_25_goals,
                p.prob_over_95_corn,
                m.fthg,
                m.ftag,
                m.hc,
                m.ac
            FROM predictions p
            INNER JOIN matches m ON m.match_id = p.match_id
            WHERE m.fthg IS NOT NULL
              AND m.ftag IS NOT NULL
              AND m.hc IS NOT NULL
              AND m.ac IS NOT NULL
        """
        df = pd.read_sql_query(query, conn)
        if df.empty:
            print("No completed matches found to grade yet.")
            return

        graded_at = datetime.now(timezone.utc).isoformat()
        updates: List[tuple] = []

        for r in df.itertuples(index=False):
            fthg, ftag, hc, ac = int(r.fthg), int(r.ftag), int(r.hc), int(r.ac)
            brier_1x2, ll_1x2 = _multiclass_1x2_metrics(
                float(r.prob_home), float(r.prob_draw), float(r.prob_away), fthg, ftag
            )

            y_o25 = 1 if (fthg + ftag) > 2 else 0
            brier_o25 = _binary_brier(float(r.prob_over_25_goals), y_o25)
            ll_o25 = _binary_log_loss(float(r.prob_over_25_goals), y_o25)

            y_o95 = 1 if (hc + ac) > 9 else 0
            brier_o95 = _binary_brier(float(r.prob_over_95_corn), y_o95)
            ll_o95 = _binary_log_loss(float(r.prob_over_95_corn), y_o95)

            updates.append(
                (
                    fthg,
                    ftag,
                    hc,
                    ac,
                    brier_1x2,
                    ll_1x2,
                    brier_o25,
                    ll_o25,
                    brier_o95,
                    ll_o95,
                    graded_at,
                    int(r.prediction_id),
                )
            )

        conn.executemany(
            """
            UPDATE predictions
            SET actual_fthg = ?,
                actual_ftag = ?,
                actual_hc = ?,
                actual_ac = ?,
                brier_1x2 = ?,
                log_loss_1x2 = ?,
                brier_o25_goals = ?,
                log_loss_o25_goals = ?,
                brier_o95_corn = ?,
                log_loss_o95_corn = ?,
                graded_at = ?
            WHERE prediction_id = ?
            """,
            updates,
        )
        conn.commit()

        summary = pd.read_sql_query(
            """
            SELECT
                model_version,
                COUNT(*) AS graded_games,
                ROUND(AVG(brier_1x2), 4) AS avg_brier_1x2,
                ROUND(AVG(log_loss_1x2), 4) AS avg_ll_1x2,
                ROUND(AVG(brier_o25_goals), 4) AS avg_brier_o25,
                ROUND(AVG(log_loss_o25_goals), 4) AS avg_ll_o25,
                ROUND(AVG(brier_o95_corn), 4) AS avg_brier_c95,
                ROUND(AVG(log_loss_o95_corn), 4) AS avg_ll_c95
            FROM predictions
            WHERE graded_at IS NOT NULL
            GROUP BY model_version
            ORDER BY model_version DESC
            """,
            conn,
        )
        print(f"[OK] Graded {len(updates)} prediction rows.\n")
        print(summary.to_string(index=False))
    finally:
        conn.close()


if __name__ == "__main__":
    evaluate_predictions()