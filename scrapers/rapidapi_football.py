"""
RapidAPI - free-api-live-football-data 래퍼
실시간 경기 정보, 선수 데이터, 라이브 스코어
"""
import http.client
import json
import os
import pandas as pd
from datetime import datetime


RAPIDAPI_HOST = "free-api-live-football-data.p.rapidapi.com"


class RapidAPIFootball:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("RAPIDAPI_KEY", "")
        self.headers = {
            "x-rapidapi-key": self.api_key,
            "x-rapidapi-host": RAPIDAPI_HOST,
            "Content-Type": "application/json",
        }

    def _get(self, endpoint: str) -> dict:
        conn = http.client.HTTPSConnection(RAPIDAPI_HOST)
        conn.request("GET", endpoint, headers=self.headers)
        res = conn.getresponse()
        data = res.read()
        conn.close()
        return json.loads(data.decode("utf-8"))

    def search_players(self, query: str) -> pd.DataFrame:
        """선수 검색"""
        data = self._get(f"/football-players-search?search={query}")
        players = data.get("response", data.get("players", []))
        if not players:
            return pd.DataFrame()
        rows = []
        for p in players:
            rows.append({
                "id": p.get("id"),
                "name": p.get("name", p.get("strPlayer", "")),
                "team": p.get("team", p.get("strTeam", "")),
                "nationality": p.get("nationality", p.get("strNationality", "")),
                "position": p.get("position", p.get("strPosition", "")),
            })
        return pd.DataFrame(rows)

    def get_live_matches(self) -> pd.DataFrame:
        """현재 진행 중인 경기"""
        data = self._get("/football-live-matches")
        matches = data.get("response", data.get("matches", []))
        rows = []
        for m in matches:
            rows.append({
                "match_id": m.get("id"),
                "home_team": m.get("homeTeam", {}).get("name", ""),
                "away_team": m.get("awayTeam", {}).get("name", ""),
                "home_score": m.get("score", {}).get("home", "-"),
                "away_score": m.get("score", {}).get("away", "-"),
                "minute": m.get("minute", ""),
                "league": m.get("league", {}).get("name", ""),
            })
        return pd.DataFrame(rows)

    def get_upcoming_matches(self, league_id: int = None) -> pd.DataFrame:
        """예정 경기 조회"""
        endpoint = "/football-upcoming-matches"
        if league_id:
            endpoint += f"?leagueId={league_id}"
        data = self._get(endpoint)
        matches = data.get("response", data.get("matches", []))
        rows = []
        for m in matches:
            rows.append({
                "match_id": m.get("id"),
                "date": m.get("date", "")[:10],
                "time": m.get("time", m.get("date", "")[11:16]),
                "home_team": m.get("homeTeam", {}).get("name", ""),
                "away_team": m.get("awayTeam", {}).get("name", ""),
                "league": m.get("league", {}).get("name", ""),
            })
        return pd.DataFrame(rows)

    def get_team_info(self, team_id: int) -> dict:
        """팀 상세 정보"""
        data = self._get(f"/football-team-info?teamId={team_id}")
        return data.get("response", data)

    def get_match_stats(self, match_id: int) -> dict:
        """경기 상세 통계"""
        data = self._get(f"/football-match-stats?matchId={match_id}")
        return data.get("response", data)
