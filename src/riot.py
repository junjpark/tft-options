"""Fetch my recent TFT matches from the Riot API and save them as JSON.

The key comes from RIOT_API_KEY in the environment or in .env (gitignored).

    python3 src/riot.py "gameName#tagLine" --region americas --count 5

Prints one line per match (end time, length, my placement) so each recording can be
matched to its match ID in data/recordings.csv.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent
REGIONS = ("americas", "asia", "europe", "sea")


def parse_env(text):
    """KEY=value lines from a .env file; ignores comments, blanks and quotes.

    >>> parse_env('# c\\n\\nRIOT_API_KEY="RGAPI-abc"\\nX = y\\n')
    {'RIOT_API_KEY': 'RGAPI-abc', 'X': 'y'}
    """
    env = {}
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip("\"'")
    return env


def api_key():
    key = os.environ.get("RIOT_API_KEY")
    if not key and (ROOT / ".env").exists():
        key = parse_env((ROOT / ".env").read_text()).get("RIOT_API_KEY")
    if not key or not key.startswith("RGAPI-"):
        sys.exit("RIOT_API_KEY missing or malformed: copy .env.example to .env and fill it in")
    return key


def get(url, key, retries=3):
    # Riot's firewall rejects urllib's default User-Agent ("error code: 1010")
    req = urllib.request.Request(url, headers={"X-Riot-Token": key, "User-Agent": "tft-options/0.1"})
    for _ in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429:  # rate limited: dev keys allow 20 req/s and 100 per 2 min
                time.sleep(int(e.headers.get("Retry-After", 10)))
                continue
            if e.code in (401, 403):
                sys.exit(f"Riot API refused the key ({e.code}). Dev keys expire every 24h: "
                         "regenerate it at developer.riotgames.com and update .env")
            raise
    sys.exit(f"still rate limited after {retries} tries: {url}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("riot_id", help='e.g. "junjul#NA1"')
    p.add_argument("--region", default="americas", choices=REGIONS)
    p.add_argument("--count", type=int, default=5)
    a = p.parse_args()
    if "#" not in a.riot_id:
        sys.exit('Riot ID must look like "gameName#tagLine"')

    key = api_key()
    base = f"https://{a.region}.api.riotgames.com"
    name, tag = (urllib.parse.quote(s) for s in a.riot_id.split("#", 1))
    # account-v1 isn't served on sea (403); accounts are global, so ask asia instead
    acct = "https://asia.api.riotgames.com" if a.region == "sea" else base
    puuid = get(f"{acct}/riot/account/v1/accounts/by-riot-id/{name}/{tag}", key)["puuid"]
    ids = get(f"{base}/tft/match/v1/matches/by-puuid/{puuid}/ids?count={a.count}", key)

    out = ROOT / "data" / "match"
    out.mkdir(parents=True, exist_ok=True)
    for mid in ids:
        path = out / f"{mid}.json"
        if path.exists():
            match = json.loads(path.read_text())
        else:
            match = get(f"{base}/tft/match/v1/matches/{mid}", key)
            path.write_text(json.dumps(match, indent=1))
        info = match["info"]
        me = next(x for x in info["participants"] if x["puuid"] == puuid)
        # game_datetime is when the game ended, not started (checked against OBS file times)
        end = datetime.fromtimestamp(info["game_datetime"] / 1000).strftime("%Y-%m-%d %H:%M")
        print(f"{mid}  ended {end}  {info['game_length'] / 60:4.1f} min  placed {me['placement']}")


if __name__ == "__main__":
    main()
