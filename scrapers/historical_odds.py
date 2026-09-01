"""
과거 경기 배당 수집 (football-data.co.uk 시즌별 CSV)

왜 필요한가: 학습 데이터(football-data.org)에는 배당이 없어서, 그동안 모델은
시장이 매긴 확률을 전혀 보지 못한 채 폼·Elo만으로 예측했다. 배당은 수백만 원이
걸린 시장의 집단 추정치라 단일 피처로는 가장 강력한 신호다.

접근 경로: 원본 사이트는 이 환경에서 TLS 단계부터 연결이 끊긴다(curl exit 35,
requests ConnectionReset). Wayback Machine 스냅샷으로 우회한다 — 시즌이 끝난
과거 데이터라 스냅샷으로도 내용이 동일하다.

쓰는 배당: Avg(여러 북메이커 평균) 개장 배당.
  - 특정 북메이커(B365 등)보다 결측이 적고 이상치에 덜 흔들린다
  - 마감(closing) 배당(AvgC*)이 더 정확하지만, 실제 예측 시점은 경기 한참 전이라
    마감 배당을 학습에 쓰면 실전에서 못 얻는 정보로 성능을 부풀리게 된다
"""
import os
import time
import requests
import pandas as pd

from scrapers.team_names import to_english

# football-data.co.uk 리그 코드 (E0 = 프리미어리그)
LEAGUE_CODES = {"EPL": "E0"}

WAYBACK_CDX = "http://web.archive.org/cdx/search/cdx"
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "data", "raw", "odds")

# 개장 배당 평균 (홈/무/원정)
ODDS_COLS = {"home": "AvgH", "draw": "AvgD", "away": "AvgA"}
# Avg가 비면 이 순서로 대체한다.
FALLBACK_COLS = [
    {"home": "B365H", "draw": "B365D", "away": "B365A"},
    {"home": "PSH", "draw": "PSD", "away": "PSA"},
    {"home": "MaxH", "draw": "MaxD", "away": "MaxA"},
]


def season_code(year_start: int) -> str:
    """2025 → '2526' (2025-26 시즌)"""
    return f"{year_start % 100:02d}{(year_start + 1) % 100:02d}"


def _source_url(season: str, league: str = "EPL") -> str:
    return f"https://www.football-data.co.uk/mmz4281/{season}/{LEAGUE_CODES[league]}.csv"


def _latest_snapshot(url: str, timeout: int = 25) -> str | None:
    """해당 URL의 가장 최근 Wayback 스냅샷 타임스탬프"""
    try:
        r = requests.get(WAYBACK_CDX, params={
            "url": url.replace("https://", "").replace("http://", ""),
            "output": "json", "limit": 20, "filter": "statuscode:200",
        }, timeout=timeout)
        r.raise_for_status()
        rows = r.json()
        if len(rows) < 2:
            return None
        return rows[-1][1]  # 마지막 행이 가장 최신
    except Exception:
        return None


def download_season(season: str, league: str = "EPL", force: bool = False,
                    timeout: int = 40) -> pd.DataFrame:
    """
    한 시즌 배당 CSV를 받아 온다. 한 번 받은 시즌은 캐시에서 읽는다
    (지난 시즌은 값이 바뀌지 않으므로).
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"{league}_{season}.csv")

    if not force and os.path.exists(cache_path):
        return pd.read_csv(cache_path)

    src = _source_url(season, league)
    snap = _latest_snapshot(src, timeout=timeout)
    if not snap:
        print(f"  [{season}] 아카이브 스냅샷 없음")
        return pd.DataFrame()

    # id_ 접미사를 붙이면 아카이브가 원본 파일을 그대로 돌려준다(툴바 삽입 없음).
    archive_url = f"http://web.archive.org/web/{snap}id_/{src}"
    try:
        r = requests.get(archive_url, timeout=timeout)
        r.raise_for_status()
    except Exception as e:
        print(f"  [{season}] 내려받기 실패: {type(e).__name__}")
        return pd.DataFrame()

    with open(cache_path, "wb") as f:
        f.write(r.content)
    df = pd.read_csv(cache_path)
    print(f"  [{season}] {len(df)}경기 (스냅샷 {snap[:8]})")
    return df


def _pick_odds(row: pd.Series) -> tuple[float, float, float] | None:
    """Avg → B365 → PS → Max 순으로 살아있는 배당 세트를 고른다."""
    for cols in [ODDS_COLS, *FALLBACK_COLS]:
        try:
            h, d, a = (float(row[cols["home"]]), float(row[cols["draw"]]), float(row[cols["away"]]))
        except (KeyError, TypeError, ValueError):
            continue
        if all(pd.notna(v) and v > 1.0 for v in (h, d, a)):
            return h, d, a
    return None


def load_odds(seasons: list[str], league: str = "EPL", force: bool = False) -> pd.DataFrame:
    """
    여러 시즌을 모아 (date, home_team, away_team, odds_home/draw/away) 표로 정규화한다.
    팀명은 학습 데이터와 같은 football-data.org 정식 표기로 바꾼다.
    """
    frames = []
    for s in seasons:
        df = download_season(s, league, force=force)
        if df.empty:
            continue

        rows = []
        for _, r in df.iterrows():
            odds = _pick_odds(r)
            if odds is None:
                continue
            home = to_english(str(r.get("HomeTeam", "")))
            away = to_english(str(r.get("AwayTeam", "")))
            if not home or not away:
                continue
            # CSV 날짜는 DD/MM/YYYY (연도 2자리인 해도 있어 dayfirst로 통일)
            date = pd.to_datetime(r.get("Date"), dayfirst=True, errors="coerce")
            if pd.isna(date):
                continue
            rows.append({
                "date": date.strftime("%Y-%m-%d"),
                "home_team": home,
                "away_team": away,
                "odds_home": odds[0],
                "odds_draw": odds[1],
                "odds_away": odds[2],
            })
        if rows:
            frames.append(pd.DataFrame(rows))
        time.sleep(0.5)  # 아카이브에 부담 주지 않기

    if not frames:
        return pd.DataFrame(columns=["date", "home_team", "away_team",
                                     "odds_home", "odds_draw", "odds_away"])
    out = pd.concat(frames, ignore_index=True)
    return out.drop_duplicates(subset=["date", "home_team", "away_team"])


def attach_odds(matches: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    """
    경기 표에 배당을 붙인다. 날짜+양팀으로 맞추되, 소스마다 경기 날짜가
    하루 어긋나는 일이 있어(현지시각 vs UTC) ±1일까지 허용해 재시도한다.
    """
    if odds.empty:
        for c in ("odds_home", "odds_draw", "odds_away"):
            matches[c] = pd.NA
        return matches

    m = matches.copy()
    merged = m.merge(odds, on=["date", "home_team", "away_team"], how="left")

    missing = merged["odds_home"].isna()
    if missing.any():
        # 날짜를 하루씩 밀어 다시 맞춰본다.
        alt = odds.copy()
        for shift in (1, -1):
            if not missing.any():
                break
            alt["date"] = (pd.to_datetime(odds["date"]) + pd.Timedelta(days=shift)).dt.strftime("%Y-%m-%d")
            patch = merged.loc[missing, ["date", "home_team", "away_team"]].merge(
                alt, on=["date", "home_team", "away_team"], how="left")
            for col in ("odds_home", "odds_draw", "odds_away"):
                merged.loc[missing, col] = patch[col].values
            missing = merged["odds_home"].isna()

    return merged


if __name__ == "__main__":
    import sys
    seasons = sys.argv[1:] or ["2526", "2627"]
    odds = load_odds(seasons)
    print(f"\n총 {len(odds)}경기 배당 수집")
    if not odds.empty:
        print(odds.head(5).to_string(index=False))
        print(f"\n기간: {odds['date'].min()} ~ {odds['date'].max()}")
