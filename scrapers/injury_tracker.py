"""
부상/결장 선수 추적
- Transfermarkt 스크래핑 (공개 데이터)
- football-data.org 선수 API
- 네이버 뉴스 키워드 감지
"""
import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import os
from fake_useragent import UserAgent
from dotenv import load_dotenv

load_dotenv()

# Transfermarkt 팀명 매핑 (영어 팀명 → URL 슬러그)
TM_TEAM_SLUGS = {
    # EPL
    "Arsenal FC": ("arsenal-fc", "11"),
    "Chelsea FC": ("fc-chelsea", "631"),
    "Liverpool FC": ("fc-liverpool", "31"),
    "Manchester City FC": ("manchester-city", "281"),
    "Manchester United FC": ("manchester-united", "985"),
    "Tottenham Hotspur FC": ("tottenham-hotspur", "148"),
    "Newcastle United FC": ("newcastle-united", "762"),
    "Aston Villa FC": ("aston-villa", "405"),
    "Brighton & Hove Albion FC": ("brighton-hove-albion", "1237"),
    "Fulham FC": ("fc-fulham", "931"),
    "AFC Bournemouth": ("afc-bournemouth", "989"),
    "Brentford FC": ("brentford-fc", "1148"),
    "Crystal Palace FC": ("crystal-palace", "873"),
    "Everton FC": ("everton-fc", "29"),
    "West Ham United FC": ("west-ham-united", "379"),
    "Wolverhampton Wanderers FC": ("wolverhampton-wanderers", "543"),
    "Leicester City FC": ("leicester-city", "1003"),
    "Ipswich Town FC": ("ipswich-town", "677"),
    "Nottingham Forest FC": ("nottingham-forest", "703"),
    "Southampton FC": ("southampton-fc", "180"),
}

INJURY_KEYWORDS_KO = [
    "부상", "결장", "불참", "수술", "이탈", "출전 불가", "재활",
    "인대", "골절", "근육", "출전정지", "퇴장", "누적경고"
]


class InjuryTracker:
    def __init__(self):
        self.ua = UserAgent()
        self.session = requests.Session()

    def _headers(self, referer: str = "https://www.transfermarkt.com"):
        return {
            "User-Agent": self.ua.random,
            "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8",
            "Referer": referer,
        }

    def _sleep(self):
        time.sleep(random.uniform(2.0, 4.0))

    def get_tm_injuries(self, team_name: str) -> pd.DataFrame:
        """Transfermarkt에서 부상 선수 목록 스크래핑"""
        if team_name not in TM_TEAM_SLUGS:
            return pd.DataFrame()

        slug, team_id = TM_TEAM_SLUGS[team_name]
        url = f"https://www.transfermarkt.com/{slug}/sperrenundverletzungen/verein/{team_id}"

        try:
            resp = self.session.get(url, headers=self._headers(), timeout=15)
            if resp.status_code != 200:
                return pd.DataFrame()

            soup = BeautifulSoup(resp.text, "lxml")
            rows = []

            for row in soup.select("table.items tbody tr"):
                cells = row.find_all("td")
                if len(cells) < 4:
                    continue
                player_el = row.select_one(".spielprofil_tooltip")
                if not player_el:
                    continue
                rows.append({
                    "team": team_name,
                    "player": player_el.text.strip(),
                    "reason": cells[3].text.strip() if len(cells) > 3 else "",
                    "return_date": cells[-1].text.strip() if cells else "",
                    "source": "transfermarkt",
                })

            self._sleep()
            return pd.DataFrame(rows)

        except Exception as e:
            return pd.DataFrame()

    def get_fd_injuries(self, team_name: str) -> pd.DataFrame:
        """football-data.org에서 팀 스쿼드 정보 (부상 상태 포함)"""
        key = os.getenv("FOOTBALL_DATA_API_KEY", "")
        if not key:
            return pd.DataFrame()

        # football-data.org는 유료 플랜에서 선수 상세 제공 — 여기선 팀 검색만
        try:
            resp = requests.get(
                "https://api.football-data.org/v4/teams",
                headers={"X-Auth-Token": key},
                params={"limit": 100},
                timeout=10,
            )
            if resp.status_code != 200:
                return pd.DataFrame()

            teams = resp.json().get("teams", [])
            matched = next((t for t in teams if t.get("name") == team_name), None)
            if not matched:
                return pd.DataFrame()

            team_id = matched["id"]
            resp2 = requests.get(
                f"https://api.football-data.org/v4/teams/{team_id}",
                headers={"X-Auth-Token": key},
                timeout=10,
            )
            if resp2.status_code != 200:
                return pd.DataFrame()

            squad = resp2.json().get("squad", [])
            rows = [
                {"team": team_name, "player": p["name"], "position": p.get("position", ""), "source": "football-data"}
                for p in squad
            ]
            return pd.DataFrame(rows)

        except Exception:
            return pd.DataFrame()

    def detect_injuries_from_news(self, news_df: pd.DataFrame, team: str) -> list[dict]:
        """뉴스에서 부상 키워드 감지"""
        alerts = []
        team_news = news_df[news_df["team"] == team] if not news_df.empty else pd.DataFrame()

        for _, row in team_news.iterrows():
            text = f"{row.get('title', '')} {row.get('description', '')}"
            matched = [kw for kw in INJURY_KEYWORDS_KO if kw in text]
            if matched:
                alerts.append({
                    "team": team,
                    "headline": row.get("title", ""),
                    "keywords": matched,
                    "date": row.get("date", ""),
                    "source": "news",
                })
        return alerts

    def get_injury_score(self, team_name: str, news_df: pd.DataFrame = None) -> dict:
        """
        팀 부상 심각도 점수 반환
        - 0.0: 부상 없음 (최상)
        - 1.0: 심각한 부상 다수
        """
        score = 0.0
        details = []

        # Transfermarkt 부상 체크
        tm_df = self.get_tm_injuries(team_name)
        if not tm_df.empty:
            n = len(tm_df)
            score += min(n * 0.1, 0.5)  # 부상 선수 1명당 0.1점, 최대 0.5
            details.extend(tm_df["player"].tolist())

        # 뉴스 부상 감지
        if news_df is not None and not news_df.empty:
            news_alerts = self.detect_injuries_from_news(news_df, team_name)
            score += min(len(news_alerts) * 0.05, 0.3)
            details.extend([a["headline"][:50] for a in news_alerts])

        return {
            "injury_score": round(min(score, 1.0), 3),
            "injured_count": len(tm_df) if not tm_df.empty else 0,
            "injury_details": details[:5],
        }
