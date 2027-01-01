import sqlite3, pandas as pd
c = sqlite3.connect("data/matches.db")
q = """
SELECT
    m.match_date,
    m.league_code,
    m.home_team || ' vs ' || m.away_team AS match_up,
    ROUND(p.exp_home_goals, 2) || '-' || ROUND(p.exp_away_goals, 2) AS xG,
    ROUND(p.exp_home_corners, 1) || '-' || ROUND(p.exp_away_corners, 1) AS xC,
    CAST(ROUND(p.prob_home * 100) AS INT) || '/' ||
    CAST(ROUND(p.prob_draw * 100) AS INT) || '/' ||
    CAST(ROUND(p.prob_away * 100) AS INT) AS p_1X2,
    p.actual_fthg || '-' || p.actual_ftag AS FT,
    p.actual_hc || '-' || p.actual_ac AS Corn,
    ROUND(p.brier_1x2, 3) AS brier_1x2
FROM predictions p
JOIN matches m ON m.match_id = p.match_id
WHERE p.graded_at IS NOT NULL
ORDER BY m.match_date DESC, p.prediction_id DESC
LIMIT 15
"""
df = pd.read_sql_query(q, c)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 240)
print(df.to_string(index=False))