"""
football-data.org API 래퍼 (무료 티어: K리그, EPL, 라리가, 분데스, 세리에A, 리그앙)
"""
import os
import requests
import pandas as pd
from datetime import datetime, timedelta
import time

BASE_URL = "https://api.football-data.org/v4"

LEAGUE_IDS = {
    "EPL": 2021,
    "라리가": 2014,
    "분데스리가": 2002,
    "세리에A": 2019,
    "리그앙": 2015,
    "월드컵": 2000,
    "브라질세리에A": 2013,
    "챔피언스리그": 2001,
}

# football-data.org 기준 실제 K리그 코드
KLEAGUE_ID = 2015  # 실제로는 아래 별도 스크래퍼 사용


class FootballDataClient:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("FOOTBALL_DATA_API_KEY", "")
        self.headers = {"X-Auth-Token": self.api_key}
        self.session = requests.Session()
        self.session.headers.update(self.headers)

    def _get(self, endpoint: str, params: dict = None) -> dict:
        url = f"{BASE_URL}/{endpoint}"
        resp = self.session.get(url, params=params, timeout=10)
        if resp.status_code == 429:
            print("Rate limit 도달, 60초 대기...")
            time.sleep(60)
            resp = self.session.get(url, params=params, timeout=10)
        resp.raise_for_status()
        return resp.json()

    def get_matches(self, competition_id: int, date_from: str = None, date_to: str = None, season: str = None) -> pd.DataFrame:
        """특정 리그의 경기 결과 가져오기"""
        if not date_from:
            date_from = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        if not date_to:
            date_to = datetime.now().strftime("%Y-%m-%d")

        params = {"dateFrom": date_from, "dateTo": date_to, "status": "FINISHED"}
        if season:
            params["season"] = season
        data = self._get(f"competitions/{competition_id}/matches", params=params)
        matches = data.get("matches", [])
        if not matches:
            return pd.DataFrame()

        rows = []
        for m in matches:
            rows.append({
                "match_id": m["id"],
                "date": m["utcDate"][:10],
                "home_team": m["homeTeam"]["name"],
                "away_team": m["awayTeam"]["name"],
                "home_score": m["score"]["fullTime"]["home"],
                "away_score": m["score"]["fullTime"]["away"],
                "result": self._result(m["score"]["fullTime"]),
                "competition": m["competition"]["name"],
            })
        return pd.DataFrame(rows)

    def get_upcoming_matches(self, competition_id: int, days: int = 7) -> pd.DataFrame:
        """다가오는 경기 일정"""
        date_from = datetime.now().strftime("%Y-%m-%d")
        date_to = (datetime.now() + timedelta(days=days)).strftime("%Y-%m-%d")

        data = self._get(
            f"competitions/{competition_id}/matches",
            params={"dateFrom": date_from, "dateTo": date_to, "status": "SCHEDULED"}
        )
        matches = data.get("matches", [])
        rows = []
        for m in matches:
            rows.append({
                "match_id": m["id"],
                "date": m["utcDate"][:10],
                "time": m["utcDate"][11:16],
                "home_team": m["homeTeam"]["name"],
                "away_team": m["awayTeam"]["name"],
                "competition": m["competition"]["name"],
            })
        return pd.DataFrame(rows)

    def get_team_standings(self, competition_id: int) -> pd.DataFrame:
        """리그 순위표"""
        data = self._get(f"competitions/{competition_id}/standings")
        standings = data.get("standings", [{}])[0].get("table", [])
        rows = []
        for s in standings:
            rows.append({
                "position": s["position"],
                "team": s["team"]["name"],
                "played": s["playedGames"],
                "won": s["won"],
                "draw": s["draw"],
                "lost": s["lost"],
                "goals_for": s["goalsFor"],
                "goals_against": s["goalsAgainst"],
                "goal_diff": s["goalDifference"],
                "points": s["points"],
            })
        return pd.DataFrame(rows)

    @staticmethod
    def _result(score: dict) -> str:
        h, a = score.get("home", 0), score.get("away", 0)
        if h is None or a is None:
            return "unknown"
        if h > a:
            return "HOME"
        elif h < a:
            return "AWAY"
        return "DRAW"
