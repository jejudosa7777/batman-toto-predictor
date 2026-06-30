"""
뉴스 감성 분석 - KR-FinBERT 또는 multilingual 모델 활용
"""
import pandas as pd
import numpy as np

try:
    from transformers import pipeline
    _TRANSFORMERS_AVAILABLE = True
except ImportError:
    _TRANSFORMERS_AVAILABLE = False


NEGATIVE_KEYWORDS = [
    "부상", "출전정지", "퇴장", "불참", "결장", "이탈", "수술",
    "패배", "연패", "슬럼프", "부진", "위기", "논란", "갈등"
]
POSITIVE_KEYWORDS = [
    "복귀", "승리", "연승", "득점왕", "우승", "컨디션", "상승세",
    "기세", "대승", "완승", "무실점", "최고", "폼"
]


class SentimentAnalyzer:
    def __init__(self, use_model: bool = False):
        self.use_model = use_model and _TRANSFORMERS_AVAILABLE
        self._pipeline = None

        if self.use_model:
            print("감성 분석 모델 로딩 중...")
            self._pipeline = pipeline(
                "text-classification",
                model="snunlp/KR-FinBert-SC",
                device=-1,
            )

    def score_text(self, text: str) -> float:
        """텍스트 감성 점수: -1.0 (부정) ~ +1.0 (긍정)"""
        if self.use_model and self._pipeline:
            return self._model_score(text)
        return self._keyword_score(text)

    def _model_score(self, text: str) -> float:
        try:
            result = self._pipeline(text[:512])[0]
            label = result["label"].upper()
            score = result["score"]
            if "POS" in label or "POSITIVE" in label:
                return score
            elif "NEG" in label or "NEGATIVE" in label:
                return -score
            return 0.0
        except Exception:
            return self._keyword_score(text)

    def _keyword_score(self, text: str) -> float:
        pos = sum(kw in text for kw in POSITIVE_KEYWORDS)
        neg = sum(kw in text for kw in NEGATIVE_KEYWORDS)
        total = pos + neg
        if total == 0:
            return 0.0
        return (pos - neg) / total

    def analyze_team_news(self, news_df: pd.DataFrame, team: str) -> dict:
        """팀 관련 뉴스 종합 감성 점수"""
        team_news = news_df[news_df["team"] == team]
        if team_news.empty:
            return {"sentiment_score": 0.0, "news_count": 0}

        scores = []
        for _, row in team_news.iterrows():
            text = f"{row.get('title', '')} {row.get('description', '')}"
            scores.append(self.score_text(text))

        return {
            "sentiment_score": float(np.mean(scores)),
            "sentiment_std": float(np.std(scores)),
            "news_count": len(scores),
            "positive_news": sum(s > 0.1 for s in scores),
            "negative_news": sum(s < -0.1 for s in scores),
        }

    def get_injury_alerts(self, news_df: pd.DataFrame, team: str) -> list:
        """부상/결장 관련 뉴스 필터링"""
        team_news = news_df[news_df["team"] == team]
        alerts = []
        injury_words = ["부상", "결장", "불참", "수술", "이탈", "출전 불가"]
        for _, row in team_news.iterrows():
            text = f"{row.get('title', '')} {row.get('description', '')}"
            if any(w in text for w in injury_words):
                alerts.append({
                    "team": team,
                    "headline": row.get("title", ""),
                    "date": row.get("date", ""),
                })
        return alerts
