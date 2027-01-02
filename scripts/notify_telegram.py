import glob
import os
import urllib.error
import urllib.parse
import urllib.request
import pandas as pd

CORE = {"E0", "SP1", "I1", "D1", "F1"}

files = sorted(
    glob.glob("reports/predictions_*.csv")
    + glob.glob("football_sim/reports/predictions_*.csv")
)
if not files:
    raise SystemExit("No prediction CSV found.")

df = pd.read_csv(files[-1])
today = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
horizon = (pd.Timestamp.utcnow() + pd.Timedelta(days=7)).strftime("%Y-%m-%d")

slate = df[(df["match_date"] >= today) & (df["match_date"] <= horizon)].copy()
if slate.empty:
    msg = f"Football Sim ({today}): no fixtures in next 7 days."
else:
    slate["tier"] = slate["league_code"].map(lambda c: "core" if c in CORE else "new")
    core_df = slate[slate["tier"] == "core"].sort_values(["match_date", "league_code", "home_team"])
    new_count = int((slate["tier"] == "new").sum())

    long = pd.concat([
        slate[["match_date", "home_team"]].rename(columns={"home_team": "team"}),
        slate[["match_date", "away_team"]].rename(columns={"away_team": "team"}),
    ])
    collisions = int(long.duplicated(subset=["match_date", "team"]).sum())

    lines = [f"Slate {today}..{horizon} | Core: {len(core_df)} | New/uncal: {new_count} | Collisions: {collisions}"]
    for _, r in core_df.head(12).iterrows():
        ph = int(round(float(r.get("prob_home", 0)) * 100))
        pd_ = int(round(float(r.get("prob_draw", 0)) * 100))
        pa = int(round(float(r.get("prob_away", 0)) * 100))
        lines.append(f"{r['match_date'][5:]} {r['league_code']} {r['home_team']} v {r['away_team']} ({ph}/{pd_}/{pa})")
    msg = "\n".join(lines)[:3900]

token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
if token and chat_id:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = urllib.parse.urlencode({"chat_id": chat_id, "text": msg}).encode()
    req = urllib.request.Request(url, data=payload, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            resp.read()
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Telegram HTTP {e.code}: {body}") from e
else:
    print(msg)