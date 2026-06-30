"""
Polymarket 월드컵 배당 수집
- 우승 확률 → 팀 강도 지수 변환
- 경기별 마켓 (있을 경우 직접 사용)
"""
import requests
import json
import math
import pandas as pd
from datetime import datetime

GAMMA_URL = "https://gamma-api.polymarket.com/markets"

# Polymarket 팀명 → football-data.org 팀명 매핑
TEAM_NAME_MAP = {
    "France": "France",
    "Argentina": "Argentina",
    "Spain": "Spain",
    "England": "England",
    "Portugal": "Portugal",
    "Germany": "Germany",
    "Netherlands": "Netherlands",
    "Brazil": "Brazil",
    "USA": "United States",
    "Norway": "Norway",
    "Japan": "Japan",
    "Morocco": "Morocco",
    "Mexico": "Mexico",
    "Belgium": "Belgium",
    "Colombia": "Colombia",
    "Canada": "Canada",
    "Ecuador": "Ecuador",
    "Paraguay": "Paraguay",
    "Australia": "Australia",
    "New Zealand": "New Zealand",
    "Uruguay": "Uruguay",
    "Switzerland": "Switzerland",
    "Croatia": "Croatia",
    "Senegal": "Senegal",
    "South Korea": "South Korea",
    "Korea Republic": "South Korea",
    "Turkey": "Turkey",
    "Egypt": "Egypt",
    "Algeria": "Algeria",
    "Saudi Arabia": "Saudi Arabia",
    "Ghana": "Ghana",
    "Ivory Coast": "Ivory Coast",
    "Tunisia": "Tunisia",
    "Sweden": "Sweden",
    "Austria": "Austria",
    "Czechia": "Czechia",
}


class PolymarketScraper:
    def __init__(self):
        self.session = requests.Session()

    def _parse_price(self, raw) -> float:
        if isinstance(raw, str):
            try:
                lst = json.loads(raw)
                return float(lst[0])
            except Exception:
                return 0.0
        if isinstance(raw, list):
            return float(raw[0])
        return 0.0

    def fetch_championship_odds(self) -> dict[str, float]:
        """
        팀별 우승 확률 수집
        반환: {"France": 0.194, "Argentina": 0.146, ...}
        """
        queries = [
            "FIFA World Cup 2026 win",
            "win the 2026 FIFA World Cup",
        ]
        raw_odds: dict[str, float] = {}

        for q in queries:
            try:
                resp = self.session.get(
                    GAMMA_URL, params={"q": q, "limit": 100}, timeout=15
                )
                for m in resp.json():
                    question = m.get("question", "")
                    if "win the 2026 fifa world cup" not in question.lower() and \
                       "win 2026 fifa world cup" not in question.lower():
                        continue
                    # "Will {Team} win the 2026 FIFA World Cup?" 파싱
                    for pm_name, fd_name in TEAM_NAME_MAP.items():
                        if pm_name.lower() in question.lower():
                            p = self._parse_price(m.get("outcomePrices"))
                            if p > 0:
                                raw_odds[fd_name] = p
                            break
            except Exception:
                continue

        return raw_odds

    def fetch_match_odds(self) -> list[dict]:
        """
        경기별 마켓 수집 (있을 경우)
        반환: [{"home_team": ..., "away_team": ..., "home_win_prob": ..., "date": ...}]
        """
        match_odds = []
        try:
            resp = self.session.get(
                GAMMA_URL,
                params={"q": "win on 2026-06", "limit": 100},
                timeout=15,
            )
            for m in resp.json():
                q = m.get("question", "")
                if "win on 2026-06" not in q.lower() and "2026-06" not in q:
                    continue
                p = self._parse_price(m.get("outcomePrices"))
                match_odds.append({"question": q, "win_prob": p})
        except Exception:
            pass
        return match_odds

    def championship_to_match_prob(
        self, home_champ: float, away_champ: float
    ) -> dict[str, float]:
        """
        우승 확률 → 경기 승리 확률 변환
        log-odds 비율로 상대 강도 계산
        (무승부 비율은 고정 28% 가정 후 나머지를 강도 비율로 분배)
        """
        eps = 1e-6
        home_champ = max(home_champ, eps)
        away_champ = max(away_champ, eps)

        # 상대 강도 비율
        total = home_champ + away_champ
        home_rel = home_champ / total
        away_rel = away_champ / total

        # 무승부 확률 28% 고정 (월드컵 조별리그 평균)
        draw_prob = 0.28
        remainder = 1.0 - draw_prob
        home_win_prob = round(home_rel * remainder, 4)
        away_win_prob = round(away_rel * remainder, 4)

        return {
            "poly_home_win": home_win_prob,
            "poly_draw": draw_prob,
            "poly_away_win": away_win_prob,
        }

    def get_team_strength_feature(
        self, team: str, all_odds: dict[str, float]
    ) -> float:
        """팀의 시장 내재 강도 (우승확률 log-scale 정규화)"""
        p = all_odds.get(team, 0.0)
        if p <= 0:
            return 0.0
        # log scale: 약팀/강팀 차이를 완만하게
        return round(math.log(p + 1e-6) / math.log(0.5 + 1e-6), 4)
