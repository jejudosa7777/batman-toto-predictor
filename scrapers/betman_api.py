"""
베트맨 프로토 승부식 경기 수집 (내부 JSON API 방식)

기존 betman_scraper.py는 Playwright로 DOM을 긁었는데, 사이트 구조가 바뀌면서
경기 대신 JS 코드 조각("var pre", "vsDIv")을 파싱하는 상태로 망가져 있었다.
또 회차 번호(gmTs)가 월드컵 회차로 하드코딩돼 있어 대회가 끝나면 아무것도 못 가져왔다.

베트맨은 화면을 그릴 때 내부 JSON API 두 개를 쓴다:
  1) inqCacheBuyAbleGameInfoList.do — 현재 판매 중인 회차 목록 (gmTs를 여기서 얻는다)
  2) gameInfoInq.do                 — 해당 회차의 전체 경기 + 배당

브라우저를 띄울 필요가 없어 훨씬 빠르고, DOM 변경에도 영향을 덜 받는다.
"""
import requests
import pandas as pd
from datetime import datetime
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

KST = "Asia/Seoul"
BASE = "https://www.betman.co.kr"
ROUNDS_URL = f"{BASE}/buyPsblGame/inqCacheBuyAbleGameInfoList.do"
GAMES_URL = f"{BASE}/buyPsblGame/gameInfoInq.do"

# 프로토 승부식. G102는 기록식이라 승/무/패 예측 대상이 아니다.
GAME_ID_WDL = "G101"

_SBM = {"_sbmInfo": {"_sbmInfo": {"debugMode": "false"}}}

# 베트맨 리그명 → 프로젝트 내부 리그 키
LEAGUE_ALIASES = {
    "잉글랜드 프리미어리그": "EPL",
    "프리미어리그": "EPL",
    "UEFA 챔피언스리그": "챔피언스리그",
    "챔피언스리그": "챔피언스리그",
    "스페인 라리가": "라리가",
    "독일 분데스리가": "분데스리가",
    "이탈리아 세리에A": "세리에A",
    "프랑스 리그앙": "리그앙",
    "K리그1": "K리그",
}


def _session() -> requests.Session:
    s = requests.Session()
    # 베트맨은 TLS 핸드셰이크 단계에서 연결을 끊는 일이 잦다(Connection reset by peer).
    # 몇 분 지나면 풀리는 일시 장애라 0/2/4/8초 간격으로 재시도한다.
    # 이걸 안 하면 08시 크론처럼 한 번 끊긴 순간에 걸린 잡이 그대로 실패 알림을 낸다.
    retry = Retry(total=4, connect=4, read=2, backoff_factor=2,
                  status_forcelist=(502, 503, 504), allowed_methods=frozenset({"POST", "GET"}))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update({
        "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"),
        "Content-Type": "application/json;charset=UTF-8",
        "Accept": "application/json, text/plain, */*",
        "Origin": BASE,
        "Referer": f"{BASE}/main/mainPage/gamebuy/gameSlip.do?gmId={GAME_ID_WDL}",
    })
    return s


def fetch_rounds(session: requests.Session = None) -> list[dict]:
    """현재 판매 중인 승부식 회차 목록 (마감 임박순)"""
    s = session or _session()
    r = s.post(ROUNDS_URL, json=_SBM, timeout=20)
    r.raise_for_status()
    games = r.json().get("protoGames", []) or []
    rounds = [g for g in games if g.get("gmId") == GAME_ID_WDL]
    return sorted(rounds, key=lambda g: g.get("saleEndDate") or 0)


def current_gmts(session: requests.Session = None) -> int | None:
    """가장 먼저 마감되는(=진행 중인) 회차 번호. 없으면 None."""
    rounds = fetch_rounds(session)
    return rounds[0]["gmTs"] if rounds else None


def fetch_games(gmts: int = None, session: requests.Session = None) -> pd.DataFrame:
    """
    회차의 전체 경기 표.
    gmts를 생략하면 현재 진행 회차를 자동으로 찾는다(하드코딩 제거).
    """
    s = session or _session()
    if gmts is None:
        gmts = current_gmts(s)
        if gmts is None:
            return pd.DataFrame()

    body = {"gmId": GAME_ID_WDL, "gmTs": gmts, "gameYear": "", **_SBM}
    r = s.post(GAMES_URL, json=body, timeout=20)
    r.raise_for_status()
    data = r.json()

    cs = data.get("compSchedules") or {}
    keys, rows = cs.get("keys"), cs.get("datas")
    if not keys or not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=keys)
    df["gmTs"] = gmts
    return df


def wdl_games(gmts: int = None, league: str = None, upcoming_only: bool = True,
              session: requests.Session = None) -> pd.DataFrame:
    """
    승/무/패(3-way) 경기만 추린 표.
    league를 주면 해당 리그만 남긴다(내부 키: EPL, 챔피언스리그 …).
    upcoming_only=True면 아직 시작하지 않은 경기만 남긴다.
      (한 회차 안에 이미 끝난 경기가 섞여 있어서, 끄면 지난 경기까지 예측하게 된다)

    반환 컬럼: league, league_ko, date(KST), home_ko, away_ko,
              odds_home, odds_draw, odds_away, neutral, match_seq, gmTs
    """
    df = fetch_games(gmts, session)
    if df.empty:
        return pd.DataFrame()

    # betTypNm이 '승무패'인 행만 3-way 경기다.
    # (같은 경기가 핸디캡·언더오버·홀짝으로 중복 등장하므로 반드시 걸러야 한다)
    df = df[df["betTypNm"] == "승무패"].copy()
    if df.empty:
        return pd.DataFrame()

    df["league"] = df["leagueName"].map(lambda x: LEAGUE_ALIASES.get(str(x).strip()))
    if league:
        df = df[df["league"] == league]
        if df.empty:
            return pd.DataFrame()

    # gameDate는 epoch 밀리초(UTC)다. 한국시간으로 바꿔야 경기 시각이 맞는다.
    kst = pd.to_datetime(df["gameDate"], unit="ms", errors="coerce", utc=True) \
            .dt.tz_convert(KST)

    out = pd.DataFrame({
        "league": df["league"],
        "league_ko": df["leagueName"],
        "date": kst,
        "home_ko": df["homeName"],
        "away_ko": df["awayName"],
        "odds_home": pd.to_numeric(df["winAllot"], errors="coerce"),
        "odds_draw": pd.to_numeric(df["drawAllot"], errors="coerce"),
        "odds_away": pd.to_numeric(df["loseAllot"], errors="coerce"),
        "neutral": df["neutral"],
        "match_seq": df["matchSeq"],
        "gmTs": df["gmTs"],
    })

    if upcoming_only:
        now = pd.Timestamp.now(tz=KST)
        out = out[out["date"].notna() & (out["date"] > now)]

    return out.sort_values("date").reset_index(drop=True)


def available_leagues(gmts: int = None, session: requests.Session = None) -> pd.Series:
    """이번 회차에 어떤 리그가 몇 경기 올라와 있는지 (리그 필터 점검용)"""
    df = fetch_games(gmts, session)
    if df.empty:
        return pd.Series(dtype=int)
    return df[df["betTypNm"] == "승무패"]["leagueName"].value_counts()


if __name__ == "__main__":
    import sys
    league = sys.argv[1] if len(sys.argv) > 1 else None

    gmts = current_gmts()
    print(f"현재 회차: {gmts}")
    print("\n[이번 회차 리그별 승무패 경기 수]")
    print(available_leagues(gmts).to_string() or "(없음)")

    games = wdl_games(gmts, league=league)
    print(f"\n[{league or '전체'}] 승무패 경기 {len(games)}건")
    if not games.empty:
        show = games.copy()
        show["date"] = show["date"].dt.strftime("%m-%d %H:%M")
        print(show[["league_ko", "date", "home_ko", "away_ko",
                    "odds_home", "odds_draw", "odds_away"]].to_string(index=False))
