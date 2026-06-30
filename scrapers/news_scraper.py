"""
뉴스 감성 분석용 스크래퍼 - 네이버 스포츠 뉴스
"""
import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
from datetime import datetime
from fake_useragent import UserAgent


class NewsScraper:
    NAVER_SEARCH_URL = "https://search.naver.com/search.naver"

    def __init__(self):
        self.ua = UserAgent()
        self.session = requests.Session()

    def _headers(self):
        return {"User-Agent": self.ua.random, "Accept-Language": "ko-KR,ko;q=0.9"}

    def _sleep(self):
        time.sleep(random.uniform(0.5, 1.5))

    def search_team_news(self, team_name: str, max_articles: int = 20) -> pd.DataFrame:
        """팀명으로 최신 뉴스 검색"""
        params = {
            "where": "news",
            "query": f"{team_name} 축구",
            "sort": "1",  # 최신순
            "nso": "so:dd,p:1w",  # 1주일 이내
        }
        resp = self.session.get(
            self.NAVER_SEARCH_URL, params=params, headers=self._headers(), timeout=10
        )
        if resp.status_code != 200:
            return pd.DataFrame()

        soup = BeautifulSoup(resp.text, "lxml")
        articles = []

        for item in soup.select(".news_area")[:max_articles]:
            try:
                title_el = item.select_one(".news_tit")
                desc_el = item.select_one(".dsc_txt_wrap")
                date_el = item.select_one(".info_group span.is_time")
                articles.append({
                    "team": team_name,
                    "title": title_el.text.strip() if title_el else "",
                    "description": desc_el.text.strip() if desc_el else "",
                    "date": date_el.text.strip() if date_el else "",
                    "scraped_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                })
            except Exception:
                continue

        self._sleep()
        return pd.DataFrame(articles)

    def get_match_news(self, home_team: str, away_team: str) -> pd.DataFrame:
        """홈/원정팀 뉴스 합쳐서 반환"""
        home_news = self.search_team_news(home_team)
        away_news = self.search_team_news(away_team)
        return pd.concat([home_news, away_news], ignore_index=True)
