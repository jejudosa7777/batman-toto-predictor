"""
베트맨 프로토 승부식 → 모델 예측 + 밸류벳 분석
사용법: python betman_predict.py --id 아이디 --pw 비밀번호 --gmts 260074
"""
import argparse
import warnings
import sys
import os
warnings.filterwarnings("ignore")

import pandas as pd
from dotenv import load_dotenv
load_dotenv()

from scrapers.betman_scraper import run_scrape
from scrapers.polymarket import PolymarketScraper
from analysis.feature_engineering import FeatureEngineer
from analysis.jinx_encoder import JinxEncoder
from models.predictor import EnsemblePredictor
from models.transformer_predictor import TransformerPredictor

NEUTRAL_VENUES = {"월드컵", "챔피언스리그"}

# 베트맨 팀명 → football-data.org 팀명 매핑
BETMAN_TEAM_MAP = {
    "한국": "South Korea", "대한민국": "South Korea", "Korea Republic": "South Korea",
    "미국": "United States", "USA": "United States",
    "일본": "Japan", "브라질": "Brazil", "독일": "Germany",
    "프랑스": "France", "스페인": "Spain", "잉글랜드": "England",
    "포르투갈": "Portugal", "아르헨티나": "Argentina", "네덜란드": "Netherlands",
    "벨기에": "Belgium", "크로아티아": "Croatia", "스위스": "Switzerland",
    "멕시코": "Mexico", "모로코": "Morocco", "세네갈": "Senegal",
    "에콰도르": "Ecuador", "파라과이": "Paraguay", "우루과이": "Uruguay",
    "캐나다": "Canada", "호주": "Australia", "일본": "Japan",
    "노르웨이": "Norway", "스웨덴": "Sweden", "터키": "Turkey",
    "이집트": "Egypt", "가나": "Ghana", "튀니지": "Tunisia",
    "콜롬비아": "Colombia", "오스트리아": "Austria", "체코": "Czechia",
    "알제리": "Algeria", "사우디아라비아": "Saudi Arabia", "이란": "Iran",
    "파나마": "Panama", "코트디부아르": "Ivory Coast", "아이보리코스트": "Ivory Coast",
    "이라크": "Iraq", "요르단": "Jordan", "보스니아": "Bosnia-Herzegovina",
    "카타르": "Qatar", "스코틀랜드": "Scotland", "뉴질랜드": "New Zealand",
    "아이티": "Haiti", "남아공": "South Africa", "남아프리카공화국": "South Africa",
    "우즈베키스탄": "Uzbekistan", "콩고": "Congo DR", "카보베르데": "Cape Verde Islands",
    "쿠라사오": "Curaçao", "쿠라카오": "Curaçao",
}


def resolve_team(name: str) -> str:
    name = name.strip()
    return BETMAN_TEAM_MAP.get(name, name)


def implied_prob(odds: float) -> float:
    """배당률 → 내재 확률 (오버라운드 미제거)"""
    return round(1 / odds, 4) if odds and odds > 1 else 0.0


def value_bet(model_prob: float, betman_odds: float, threshold: float = 0.05) -> bool:
    """모델 확률이 베트맨 내재 확률보다 threshold 이상 높으면 밸류벳"""
    if not betman_odds or betman_odds <= 1:
        return False
    implied = implied_prob(betman_odds)
    return (model_prob / 100) - implied > threshold


def predict_betman_games(user_id: str, user_pw: str, gmts: str = "260074",
                         league: str = "월드컵", sport_filter: str = "SC"):
    print(f"\n{'='*60}")
    print(f"  베트맨 프로토 승부식 예측 — {league}")
    print(f"{'='*60}")

    # ── 베트맨 경기 목록 수집 ──────────────────────────────────
    print("\n[1] 베트맨 경기 목록 수집 중...")
    games = run_scrape(user_id, user_pw, gmts)

    if not games:
        print("  경기 목록 수집 실패. 아이디/비밀번호 또는 gmTs를 확인하세요.")
        return

    # 축구(월드컵)만 필터
    wc_games = [g for g in games
                if not g.get("sport") or
                any(k in str(g.get("sport", "")).upper() for k in ["SC", "FIFA", "월드", "WORLD", "축구", ""])]
    print(f"  수집: 전체 {len(games)}건 / 월드컵 축구 {len(wc_games)}건")

    if not wc_games:
        wc_games = games  # 필터 실패 시 전체 사용

    # ── 모델 로드 ──────────────────────────────────────────────
    print("\n[2] 모델 로드 중...")
    matches = pd.read_csv(f"./data/processed/{league}_matches.csv")
    fe = FeatureEngineer(n_form=5)
    is_neutral = league in NEUTRAL_VENUES
    jinx_enc = JinxEncoder(min_grade="C", use_model_only=True, neutral_venue=is_neutral)
    ensemble = EnsemblePredictor()
    tf_predictor = TransformerPredictor(seq_len=10)
    try:
        ensemble.load()
        tf_predictor.load()
    except FileNotFoundError:
        print("  모델 없음 → python app.py --mode train --league 월드컵 먼저 실행")
        return

    # ── Polymarket 배당 ────────────────────────────────────────
    print("\n[3] Polymarket 배당 수집 중...")
    poly_odds = {}
    if is_neutral:
        try:
            pm = PolymarketScraper()
            poly_odds = pm.fetch_championship_odds()
            print(f"  {len(poly_odds)}팀 확률 수집")
        except Exception as e:
            print(f"  실패: {e}")

    pm_scraper = PolymarketScraper()

    # ── 경기별 예측 ────────────────────────────────────────────
    print(f"\n[4] {len(wc_games)}경기 예측 중...\n")
    today = pd.Timestamp.now().strftime("%Y-%m-%d")

    print(f"{'번호':<5} {'경기':<35} {'예측':<8} {'신뢰도':>6}  {'베배당':>14}  {'모델확률':>20}  {'밸류'}")
    print(f"{'':5} {'':35} {'':8} {'':6}  {'홈/무/원':>14}  {'홈%/무%/원%':>20}  {''}")
    print("─" * 100)

    recommendations = []

    for g in wc_games:
        home_raw = g.get("home", "")
        away_raw = g.get("away", "")
        game_no = g.get("game_no", "")
        game_date = g.get("date", today)[:10] or today

        if not home_raw or not away_raw:
            continue

        home = resolve_team(home_raw)
        away = resolve_team(away_raw)

        odds_h = g.get("odds_home")
        odds_d = g.get("odds_draw")
        odds_a = g.get("odds_away")

        try:
            features = fe.build_match_features(
                matches, home, away, game_date, poly_odds=poly_odds or None
            )
            jinx_feats = jinx_enc.get_input_features(matches, home, away, game_date)
            jinx_corr = jinx_enc.compute_logit_correction(matches, home, away, game_date)
            ens_pred = ensemble.predict(features)
            tf_pred = tf_predictor.predict(features, jinx_feats, jinx_corr)

            # Polymarket 보정
            pm_home = poly_odds.get(home, 0.0)
            pm_away = poly_odds.get(away, 0.0)
            total_champ = pm_home + pm_away
            if total_champ > 0:
                pm_probs = {
                    "poly_home_win": pm_home / total_champ * 0.72,
                    "poly_away_win": pm_away / total_champ * 0.72,
                    "poly_draw": 0.28,
                }
                final = {
                    "홈 승":   round(ens_pred["probabilities"]["홈 승"]*0.5 +
                                    tf_pred["probabilities"]["홈 승"]*0.3 +
                                    pm_probs["poly_home_win"]*100*0.2, 1),
                    "무승부":  round(ens_pred["probabilities"]["무승부"]*0.5 +
                                    tf_pred["probabilities"]["무승부"]*0.3 +
                                    pm_probs["poly_draw"]*100*0.2, 1),
                    "원정 승": round(ens_pred["probabilities"]["원정 승"]*0.5 +
                                    tf_pred["probabilities"]["원정 승"]*0.3 +
                                    pm_probs["poly_away_win"]*100*0.2, 1),
                }
            else:
                final = {
                    "홈 승":   round(ens_pred["probabilities"]["홈 승"]*0.6 +
                                    tf_pred["probabilities"]["홈 승"]*0.4, 1),
                    "무승부":  round(ens_pred["probabilities"]["무승부"]*0.6 +
                                    tf_pred["probabilities"]["무승부"]*0.4, 1),
                    "원정 승": round(ens_pred["probabilities"]["원정 승"]*0.6 +
                                    tf_pred["probabilities"]["원정 승"]*0.4, 1),
                }

            pred = max(final, key=final.get)
            conf = final[pred]
            tier = "★★★" if conf >= 60 else "★★☆" if conf >= 45 else "★☆☆"

            # 밸류벳 분석
            value_flags = []
            if odds_h and value_bet(final["홈 승"], odds_h):
                value_flags.append(f"홈(배당{odds_h})")
            if odds_d and value_bet(final["무승부"], odds_d):
                value_flags.append(f"무(배당{odds_d})")
            if odds_a and value_bet(final["원정 승"], odds_a):
                value_flags.append(f"원정(배당{odds_a})")

            odds_str = f"{odds_h or '-'}/{odds_d or '-'}/{odds_a or '-'}"
            prob_str = f"{final['홈 승']}%/{final['무승부']}%/{final['원정 승']}%"
            value_str = " VALUE→" + ",".join(value_flags) if value_flags else ""
            game_str = f"{home_raw} vs {away_raw}"

            print(f"{game_no:<5} {game_str:<35} {pred:<8} {conf:>5.1f}%  {odds_str:>14}  {prob_str:>20} {value_str}")

            recommendations.append({
                "번호": game_no,
                "경기": f"{home_raw} vs {away_raw}",
                "날짜": game_date,
                "예측": pred,
                "신뢰도": f"{conf}%",
                "등급": tier,
                "홈승%": final["홈 승"],
                "무승부%": final["무승부"],
                "원정승%": final["원정 승"],
                "베트맨_홈배당": odds_h,
                "베트맨_무배당": odds_d,
                "베트맨_원정배당": odds_a,
                "밸류벳": ", ".join(value_flags),
                "폴리마켓_홈우승%": round(poly_odds.get(home, 0) * 100, 2),
                "폴리마켓_원정우승%": round(poly_odds.get(away, 0) * 100, 2),
            })

        except Exception as e:
            game_str = f"{home_raw} vs {away_raw}"
            print(f"{game_no:<5} {game_str:<35} 예측 실패: {e}")

    print("─" * 100)

    # 밸류벳 요약
    value_bets = [r for r in recommendations if r["밸류벳"]]
    if value_bets:
        print(f"\n[밸류벳 후보 {len(value_bets)}건]")
        for r in value_bets:
            print(f"  {r['번호']:5} {r['경기']:35} → {r['밸류벳']}")

    # 고신뢰도 요약
    high_conf = [r for r in recommendations if float(r["신뢰도"].strip("%")) >= 60]
    if high_conf:
        print(f"\n[HIGH 신뢰도 (60%+) {len(high_conf)}건]")
        for r in high_conf:
            print(f"  {r['번호']:5} {r['경기']:35} → {r['예측']} {r['신뢰도']} {r['등급']}")

    # CSV 저장
    from datetime import datetime
    out = f"./output/betman_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    os.makedirs("./output", exist_ok=True)
    pd.DataFrame(recommendations).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n[저장] {out}")

    return recommendations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="베트맨 프로토 승부식 예측")
    parser.add_argument("--id", default="", help="베트맨 아이디 (선택)")
    parser.add_argument("--pw", default="", help="베트맨 비밀번호 (선택)")
    parser.add_argument("--gmts", default="260074", help="게임 회차 번호 (URL의 gmTs)")
    parser.add_argument("--league", default="월드컵", help="학습 데이터 리그")
    args = parser.parse_args()

    predict_betman_games(args.id, args.pw, args.gmts, args.league)
