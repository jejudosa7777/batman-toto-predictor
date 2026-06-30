"""
토토예측기 메인 - 추천 출력
사용법: python app.py --mode recommend --league EPL2
        python app.py --mode train --league EPL
"""
import argparse
import os
import sys
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

from scrapers.football_data import FootballDataClient, LEAGUE_IDS
from scrapers.odds_scraper import OddsScraper
from scrapers.news_scraper import NewsScraper
from scrapers.injury_tracker import InjuryTracker
from scrapers.polymarket import PolymarketScraper
from analysis.feature_engineering import FeatureEngineer
from analysis.sentiment import SentimentAnalyzer
from analysis.jinx_encoder import JinxEncoder
from models.predictor import EnsemblePredictor
from models.transformer_predictor import TransformerPredictor

DATA_DIR = os.getenv("DATA_DIR", "./data")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./output")

# 중립 경기장 리그 (홈 어드밴티지 보정 제거)
NEUTRAL_VENUES = {"월드컵", "챔피언스리그"}


STATE_DIR = "./state"


def get_or_load_matches(
    client: FootballDataClient,
    league_name: str,
    comp_id: int,
    force_refresh: bool = False,
) -> pd.DataFrame:
    cache_path = os.path.join(DATA_DIR, "processed", f"{league_name}_matches.csv")

    if not force_refresh and os.path.exists(cache_path):
        df = pd.read_csv(cache_path)
        print(f"[캐시] {league_name} 경기 데이터 로드: {len(df)}건")
        return df

    print(f"[API] {league_name} 경기 데이터 수집 중...")
    df = client.get_matches(comp_id)

    if not df.empty:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        # 기존 캐시와 병합 (중복 제거 후 저장)
        if os.path.exists(cache_path):
            existing = pd.read_csv(cache_path)
            merged = pd.concat([existing, df]).drop_duplicates(
                subset=["date", "home_team", "away_team"]
            ).sort_values("date").reset_index(drop=True)
            merged.to_csv(cache_path, index=False)
            new_count = len(merged) - len(existing)
            print(f"  → 신규 {new_count}건 추가 (총 {len(merged)}건): {cache_path}")
            return merged
        df.to_csv(cache_path, index=False)
        print(f"  → {len(df)}건 저장: {cache_path}")
    return df


def _load_state(league_name: str) -> dict:
    os.makedirs(STATE_DIR, exist_ok=True)
    path = os.path.join(STATE_DIR, f"{league_name}.json")
    if os.path.exists(path):
        import json
        with open(path) as f:
            return json.load(f)
    return {"last_trained_date": "2020-01-01", "last_run": None, "trained_matches": 0}


def _save_state(league_name: str, state: dict):
    import json
    os.makedirs(STATE_DIR, exist_ok=True)
    path = os.path.join(STATE_DIR, f"{league_name}.json")
    with open(path, "w") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def train_mode(league_name: str):
    import numpy as np
    client = FootballDataClient()
    comp_id = LEAGUE_IDS.get(league_name)
    if not comp_id:
        print(f"지원하지 않는 리그: {league_name}")
        return

    matches = get_or_load_matches(client, league_name, comp_id)
    if matches.empty:
        print("경기 데이터 없음. API 키를 확인하세요.")
        return

    # Polymarket 우승 확률 수집
    poly_odds = {}
    if league_name in NEUTRAL_VENUES:
        print("Polymarket 우승 확률 수집 중...")
        pm = PolymarketScraper()
        poly_odds = pm.fetch_championship_odds()
        print(f"  → {len(poly_odds)}개 팀 확률 수집")
        for team, p in sorted(poly_odds.items(), key=lambda x: -x[1])[:8]:
            print(f"     {team:20} {p*100:.1f}%")

    print("\n피처 엔지니어링 중...")
    fe = FeatureEngineer(n_form=5)
    train_df = fe.build_training_dataset(matches, poly_odds=poly_odds if poly_odds else None)
    print(f"  → 학습 샘플: {len(train_df)}건")

    print("XGBoost/LightGBM 앙상블 학습 중...")
    predictor = EnsemblePredictor()
    result = predictor.train(train_df)
    print(f"\n[앙상블] 검증 정확도: {result['accuracy']:.3f} ({result['accuracy']*100:.1f}%)")
    print(result["report"])
    imp = predictor.feature_importance().head(10)
    print("\n[주요 피처 TOP 10]")
    print(imp.to_string(index=False))

    print("\n징크스 피처 행렬 생성 중...")
    is_neutral = league_name in NEUTRAL_VENUES
    jinx_enc = JinxEncoder(min_grade="C", use_model_only=True, neutral_venue=is_neutral)
    print(f"  → 징크스 피처 차원: {jinx_enc.feature_dim}")
    jinx_rows = []
    for _, row in train_df.iterrows():
        jf = jinx_enc.get_input_features(matches, row["home_team"], row["away_team"], row["date"])
        jinx_rows.append(jf)
    jinx_matrix = np.stack(jinx_rows)

    print("\nTransformer (MPS) 학습 중...")
    tf_predictor = TransformerPredictor(seq_len=10)
    tf_result = tf_predictor.train(train_df, jinx_matrix, epochs=80)
    print(f"\n[Transformer] 검증 정확도: {tf_result['accuracy']:.3f} ({tf_result['accuracy']*100:.1f}%)")
    print(f"디바이스: {tf_result['device']}")
    print(tf_result["report"])


def recommend_mode(league_name: str, days_ahead: int = 7, use_news: bool = True):
    client = FootballDataClient()
    comp_id = LEAGUE_IDS.get(league_name)
    if not comp_id:
        print(f"지원하지 않는 리그: {league_name}")
        return

    # 과거 데이터 로드
    matches = get_or_load_matches(client, league_name, comp_id)

    # 예정 경기 가져오기
    upcoming = client.get_upcoming_matches(comp_id, days=days_ahead)
    if upcoming.empty:
        print(f"향후 {days_ahead}일 예정 경기 없음.")
        return

    print(f"\n{'='*60}")
    print(f"  {league_name} 예측 추천 ({datetime.now().strftime('%Y-%m-%d %H:%M')})")
    print(f"{'='*60}")

    ensemble = EnsemblePredictor()
    tf_predictor = TransformerPredictor(seq_len=10)
    try:
        ensemble.load()
        tf_predictor.load()
    except FileNotFoundError:
        print("모델 없음 → 먼저 --mode train 실행하세요.")
        return

    fe = FeatureEngineer(n_form=5)
    is_neutral = league_name in NEUTRAL_VENUES
    jinx_enc = JinxEncoder(min_grade="C", use_model_only=True, neutral_venue=is_neutral)
    news_scraper = NewsScraper()
    sentiment = SentimentAnalyzer(use_model=False)
    injury_tracker = InjuryTracker()
    import numpy as np

    # Polymarket 우승 확률 (중립 경기장 리그만)
    poly_odds = {}
    if is_neutral:
        print("Polymarket 배당 수집 중...")
        pm = PolymarketScraper()
        poly_odds = pm.fetch_championship_odds()
        print(f"  → {len(poly_odds)}개 팀 확률 수집 완료")

    recommendations = []

    for _, match in upcoming.iterrows():
        home = match["home_team"]
        away = match["away_team"]
        date = match["date"]

        if pd.isna(home) or pd.isna(away) or not str(home).strip() or not str(away).strip():
            continue

        try:
            features = fe.build_match_features(
                matches, home, away, date,
                poly_odds=poly_odds if poly_odds else None,
            )
        except Exception:
            continue

        # Polymarket 시장 확률
        pm_probs = {}
        if poly_odds:
            pm = PolymarketScraper()
            home_champ = poly_odds.get(home, 0.0)
            away_champ = poly_odds.get(away, 0.0)
            pm_probs = pm.championship_to_match_prob(home_champ, away_champ)

        # 징크스 피처 & logit 보정
        jinx_feats = jinx_enc.get_input_features(matches, home, away, date)
        jinx_corr = jinx_enc.compute_logit_correction(matches, home, away, date)

        # 앙상블 예측
        ens_pred = ensemble.predict(features)

        # Transformer + 징크스 예측
        try:
            tf_pred = tf_predictor.predict(features, jinx_feats, jinx_corr)
            # 앙상블 가중치: Polymarket 있으면 5:3:2, 없으면 6:4
            if pm_probs:
                final_probs = {
                    "홈 승":   round(
                        ens_pred["probabilities"]["홈 승"] * 0.5 +
                        tf_pred["probabilities"]["홈 승"] * 0.3 +
                        pm_probs["poly_home_win"] * 100 * 0.2, 1),
                    "무승부":  round(
                        ens_pred["probabilities"]["무승부"] * 0.5 +
                        tf_pred["probabilities"]["무승부"] * 0.3 +
                        pm_probs["poly_draw"] * 100 * 0.2, 1),
                    "원정 승": round(
                        ens_pred["probabilities"]["원정 승"] * 0.5 +
                        tf_pred["probabilities"]["원정 승"] * 0.3 +
                        pm_probs["poly_away_win"] * 100 * 0.2, 1),
                }
            else:
                final_probs = {
                    "홈 승":   round(ens_pred["probabilities"]["홈 승"] * 0.6 + tf_pred["probabilities"]["홈 승"] * 0.4, 1),
                    "무승부":  round(ens_pred["probabilities"]["무승부"] * 0.6 + tf_pred["probabilities"]["무승부"] * 0.4, 1),
                    "원정 승": round(ens_pred["probabilities"]["원정 승"] * 0.6 + tf_pred["probabilities"]["원정 승"] * 0.4, 1),
                }
            best = max(final_probs, key=final_probs.get)
            conf = final_probs[best]
            prediction = {
                "prediction": best,
                "confidence": conf,
                "confidence_tier": "HIGH" if conf >= 60 else "MEDIUM" if conf >= 45 else "LOW",
                "probabilities": final_probs,
            }
        except Exception:
            prediction = ens_pred

        # 뉴스 감성 + 부상 감지
        empty_news = pd.DataFrame(columns=["team", "title", "description", "date"])
        if use_news:
            try:
                news_df = news_scraper.get_match_news(home, away)
                if "team" not in news_df.columns:
                    news_df = empty_news
            except Exception:
                news_df = empty_news
        else:
            news_df = empty_news

        home_sentiment = sentiment.analyze_team_news(news_df, home)
        away_sentiment = sentiment.analyze_team_news(news_df, away)
        home_injury = injury_tracker.get_injury_score(home, news_df)
        away_injury = injury_tracker.get_injury_score(away, news_df)

        probs = dict(prediction["probabilities"])
        if home_injury["injury_score"] > 0.3:
            penalty = home_injury["injury_score"] * 5
            probs["홈 승"] = max(probs["홈 승"] - penalty, 1.0)
        if away_injury["injury_score"] > 0.3:
            penalty = away_injury["injury_score"] * 5
            probs["원정 승"] = max(probs["원정 승"] - penalty, 1.0)

        rec = {
            "경기": f"{home} vs {away}",
            "날짜": date,
            "예측": prediction["prediction"],
            "신뢰도": f"{prediction['confidence']}%",
            "등급": prediction["confidence_tier"],
            "홈승%": probs["홈 승"],
            "무승부%": probs["무승부"],
            "원정승%": probs["원정 승"],
            "홈_감성": round(home_sentiment["sentiment_score"], 3),
            "원정_감성": round(away_sentiment["sentiment_score"], 3),
            "홈_부상점수": home_injury["injury_score"],
            "원정_부상점수": away_injury["injury_score"],
            "홈_부상선수": ", ".join(home_injury["injury_details"][:3]),
            "원정_부상선수": ", ".join(away_injury["injury_details"][:3]),
            "징크스_홈보정": round(jinx_corr.get("home", 0.0), 4),
            "징크스_무보정": round(jinx_corr.get("draw", 0.0), 4),
            "징크스_원정보정": round(jinx_corr.get("away", 0.0), 4),
            "폴리마켓_홈우승%": round(poly_odds.get(home, 0.0) * 100, 2),
            "폴리마켓_원정우승%": round(poly_odds.get(away, 0.0) * 100, 2),
            "폴리마켓_홈경기승%": round(pm_probs.get("poly_home_win", 0.0) * 100, 1),
            "폴리마켓_원정경기승%": round(pm_probs.get("poly_away_win", 0.0) * 100, 1),
        }
        recommendations.append(rec)

        _print_match(rec, home_injury, away_injury, pm_probs)

    if recommendations:
        out_path = os.path.join(OUTPUT_DIR, f"{league_name}_{datetime.now().strftime('%Y%m%d')}_추천.csv")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        pd.DataFrame(recommendations).to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"\n[저장] {out_path}")


def _print_match(rec: dict, home_injury: dict, away_injury: dict, pm_probs: dict = None):
    tier_emoji = {"HIGH": "★★★", "MEDIUM": "★★☆", "LOW": "★☆☆"}.get(rec["등급"], "")
    print(f"\n{'─'*50}")
    print(f"  {rec['경기']}  ({rec['날짜']})")
    print(f"  예측: {rec['예측']}  {tier_emoji}  신뢰도: {rec['신뢰도']}")
    print(f"  확률: 홈승 {rec['홈승%']}% | 무승부 {rec['무승부%']}% | 원정승 {rec['원정승%']}%")
    # Polymarket 시장 확률 표시
    if pm_probs and (pm_probs.get("poly_home_win", 0) > 0 or pm_probs.get("poly_away_win", 0) > 0):
        hw = rec.get("폴리마켓_홈우승%", 0.0)
        aw = rec.get("폴리마켓_원정우승%", 0.0)
        hm = rec.get("폴리마켓_홈경기승%", 0.0)
        am = rec.get("폴리마켓_원정경기승%", 0.0)
        print(f"  [Polymarket] 홈경기승 {hm}% | 원정경기승 {am}% (우승확률: {hw}% vs {aw}%)")
    print(f"  감성: 홈팀 {rec['홈_감성']:+.3f} / 원정팀 {rec['원정_감성']:+.3f}")
    jh = rec.get("징크스_홈보정", 0.0)
    jd = rec.get("징크스_무보정", 0.0)
    ja = rec.get("징크스_원정보정", 0.0)
    if any(abs(v) > 0.001 for v in [jh, jd, ja]):
        print(f"  징크스 보정: 홈{jh:+.4f} | 무{jd:+.4f} | 원정{ja:+.4f}")
    if home_injury.get("injury_score", 0) > 0:
        players = rec.get("홈_부상선수", "")
        print(f"  ⚠ 홈팀 부상 (점수 {home_injury['injury_score']:.2f}): {players or '확인 필요'}")
    if away_injury.get("injury_score", 0) > 0:
        players = rec.get("원정_부상선수", "")
        print(f"  ⚠ 원정팀 부상 (점수 {away_injury['injury_score']:.2f}): {players or '확인 필요'}")


def incremental_train_mode(league_name: str, matches: pd.DataFrame):
    """
    기존 모델을 새 데이터로 증분 학습.
    - 앙상블: 전체 데이터로 재학습 (빠름, <1초)
    - Transformer: 기존 가중치 유지하고 저 LR로 파인튜닝 (20 에폭)
    """
    import numpy as np

    is_neutral = league_name in NEUTRAL_VENUES

    # Polymarket 우승 확률
    poly_odds = {}
    if is_neutral:
        try:
            pm = PolymarketScraper()
            poly_odds = pm.fetch_championship_odds()
            print(f"  [Polymarket] {len(poly_odds)}팀 확률 수집")
        except Exception as e:
            print(f"  [Polymarket] 수집 실패: {e}")

    fe = FeatureEngineer(n_form=5)
    train_df = fe.build_training_dataset(matches, poly_odds=poly_odds if poly_odds else None)

    if len(train_df) < 10:
        print(f"  학습 샘플 부족 ({len(train_df)}건) → 건너뜀")
        return False

    # ── 앙상블 재학습 ──────────────────────────────────────────────
    print(f"  앙상블 재학습 ({len(train_df)}건)...")
    predictor = EnsemblePredictor()
    result = predictor.train(train_df)
    print(f"  앙상블 정확도: {result['accuracy']*100:.1f}%")

    # ── Transformer 파인튜닝 ───────────────────────────────────────
    print(f"  Transformer 파인튜닝 (20 에폭, LR=5e-5)...")
    jinx_enc = JinxEncoder(min_grade="C", use_model_only=True, neutral_venue=is_neutral)
    jinx_rows = []
    for _, row in train_df.iterrows():
        jf = jinx_enc.get_input_features(matches, row["home_team"], row["away_team"], row["date"])
        jinx_rows.append(jf)
    jinx_matrix = np.stack(jinx_rows)

    tf_predictor = TransformerPredictor(seq_len=10)
    try:
        tf_predictor.load()
        tf_result = tf_predictor.finetune(train_df, jinx_matrix, epochs=20, lr=5e-5)
        print(f"  Transformer 정확도: {tf_result['accuracy']*100:.1f}%")
    except Exception as e:
        print(f"  파인튜닝 실패 ({e}) → 전체 재학습")
        tf_result = tf_predictor.train(train_df, jinx_matrix, epochs=40)
        print(f"  Transformer 재학습 정확도: {tf_result['accuracy']*100:.1f}%")

    return True


def auto_mode(league_name: str):
    """
    자동 실행 파이프라인:
    1. 최신 경기 데이터 수집 (API 갱신)
    2. 신규 완료 경기 감지
    3. 신규 경기 있으면 증분 학습
    4. 추천 실행 및 결과 출력
    5. 상태 파일 갱신
    """
    now = datetime.now()
    print(f"\n{'='*60}")
    print(f"  [AUTO] {league_name} 자동 실행 — {now.strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*60}")

    state = _load_state(league_name)
    last_trained = state.get("last_trained_date", "2020-01-01")

    client = FootballDataClient()
    comp_id = LEAGUE_IDS.get(league_name)
    if not comp_id:
        print(f"지원하지 않는 리그: {league_name}")
        return

    # 1. API에서 최신 데이터 수집 (캐시 갱신)
    matches = get_or_load_matches(client, league_name, comp_id, force_refresh=True)
    if matches.empty:
        print("경기 데이터 없음. 종료.")
        return

    # 2. 신규 완료 경기 감지
    completed = matches[
        (matches["date"] > last_trained) &
        (matches["result"].notna()) &
        (matches["result"] != "")
    ]
    print(f"\n[증분 학습 체크] 마지막 학습: {last_trained} | 신규 완료 경기: {len(completed)}건")

    # 3. 증분 학습
    trained = False
    if len(completed) > 0:
        print(f"  → {len(completed)}건 신규 경기로 증분 학습 시작")
        trained = incremental_train_mode(league_name, matches)
        if trained:
            state["last_trained_date"] = now.strftime("%Y-%m-%d")
            state["trained_matches"] = state.get("trained_matches", 0) + len(completed)
            print(f"  → 증분 학습 완료 (누적 학습 경기: {state['trained_matches']}건)")
    else:
        print("  → 신규 경기 없음, 기존 모델로 추천")

    # 4. 추천 실행
    print()
    recommend_mode(league_name, days_ahead=7, use_news=False)

    # 5. 상태 저장
    state["last_run"] = now.isoformat()
    _save_state(league_name, state)
    print(f"\n[상태 저장] {STATE_DIR}/{league_name}.json")


def main():
    parser = argparse.ArgumentParser(description="축구 토토 예측기")
    parser.add_argument("--mode", choices=["train", "recommend", "auto", "train-transformer"], default="recommend")
    parser.add_argument("--league", choices=list(LEAGUE_IDS.keys()), default="월드컵")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--no-news", action="store_true", help="뉴스 스크래핑 생략 (빠름)")
    args = parser.parse_args()

    if args.mode == "train":
        train_mode(args.league)
    elif args.mode == "auto":
        auto_mode(args.league)
    else:
        recommend_mode(args.league, days_ahead=args.days, use_news=not args.no_news)


if __name__ == "__main__":
    main()
