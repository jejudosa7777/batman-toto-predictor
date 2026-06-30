"""
배당률 수집 - OddsPortal (퍼블릭 데이터) 및 다음/네이버 스포츠
"""
import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
from fake_useragent import UserAgent


class OddsScraper:
    def __init__(self):
        self.ua = UserAgent()
        self.session = requests.Session()

    def _headers(self):
        return {
            "User-Agent": self.ua.random,
            "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }

    def _sleep(self, min_s=1.0, max_s=3.0):
        time.sleep(random.uniform(min_s, max_s))

    def get_oddsportal_odds(self, league_url: str) -> pd.DataFrame:
        """
        OddsPortal에서 배당률 수집
        league_url 예시: https://www.oddsportal.com/football/south-korea/k-league-1/results/
        """
        resp = self.session.get(league_url, headers=self._headers(), timeout=15)
        if resp.status_code != 200:
            print(f"OddsPortal 접근 실패: {resp.status_code}")
            return pd.DataFrame()

        soup = BeautifulSoup(resp.text, "lxml")
        rows = []

        for row in soup.select("div[data-testid='match-row']"):
            try:
                teams = row.select(".participant-name")
                if len(teams) < 2:
                    continue
                odds_cells = row.select(".odds-cell")
                if len(odds_cells) < 3:
                    continue
                rows.append({
                    "home_team": teams[0].text.strip(),
                    "away_team": teams[1].text.strip(),
                    "odds_home": float(odds_cells[0].text.strip() or 0),
                    "odds_draw": float(odds_cells[1].text.strip() or 0),
                    "odds_away": float(odds_cells[2].text.strip() or 0),
                })
            except (ValueError, IndexError):
                continue

        self._sleep()
        return pd.DataFrame(rows)

    def get_implied_probabilities(self, odds_home: float, odds_draw: float, odds_away: float) -> dict:
        """배당률 → 내재 확률 변환 (마진 제거 포함)"""
        if 0 in (odds_home, odds_draw, odds_away):
            return {}

        raw_home = 1 / odds_home
        raw_draw = 1 / odds_draw
        raw_away = 1 / odds_away
        total = raw_home + raw_draw + raw_away  # 마진 포함 합계 (보통 1.05~1.10)

        return {
            "prob_home": round(raw_home / total, 4),
            "prob_draw": round(raw_draw / total, 4),
            "prob_away": round(raw_away / total, 4),
            "bookmaker_margin": round((total - 1) * 100, 2),
        }

    def find_value_bets(self, model_probs: dict, market_odds: dict, threshold: float = 0.05) -> list:
        """
        밸류 베팅 탐지: 모델 확률 > 시장 내재 확률 + threshold 인 경우
        model_probs: {"home": 0.55, "draw": 0.25, "away": 0.20}
        market_odds: {"home": 1.80, "draw": 3.40, "away": 4.50}
        """
        implied = self.get_implied_probabilities(
            market_odds["home"], market_odds["draw"], market_odds["away"]
        )
        if not implied:
            return []

        value_bets = []
        mapping = [
            ("홈 승", "home", "prob_home", market_odds["home"]),
            ("무승부", "draw", "prob_draw", market_odds["draw"]),
            ("원정 승", "away", "prob_away", market_odds["away"]),
        ]
        for label, key, prob_key, odds in mapping:
            model_p = model_probs.get(key, 0)
            market_p = implied.get(prob_key, 0)
            edge = model_p - market_p
            if edge > threshold:
                ev = model_p * odds - 1  # 기대값
                value_bets.append({
                    "bet": label,
                    "odds": odds,
                    "model_prob": model_p,
                    "market_prob": market_p,
                    "edge": round(edge, 4),
                    "expected_value": round(ev, 4),
                })

        return sorted(value_bets, key=lambda x: x["edge"], reverse=True)
