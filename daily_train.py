"""
매일 13시 — 당일 완료 경기 결과 수집 → 증분 학습 → 적중률 리포트
"""
import sys, os, warnings, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import requests
from dotenv import load_dotenv
from datetime import datetime, timedelta
load_dotenv()

from scrapers.football_data import FootballDataClient, LEAGUE_IDS
from scrapers.polymarket import PolymarketScraper
from analysis.feature_engineering import FeatureEngineer
from analysis.jinx_encoder import JinxEncoder
from analysis.blender import PredictionBlender, TRANSFORMER_DISABLED_LEAGUES, odds_to_market_probs
from models.predictor import EnsemblePredictor
from models.transformer_predictor import TransformerPredictor

WORKDIR = os.path.dirname(__file__)
STATE_DIR = os.path.join(WORKDIR, "state")
DATA_DIR = os.path.join(WORKDIR, "data/processed")

TEAM_MAP = {
    "South Korea": "South Korea", "Curaçao": "Curaçao",
    "Ivory Coast": "Ivory Coast", "Ecuador": "Ecuador",
    "Germany": "Germany", "Japan": "Japan", "Sweden": "Sweden",
    "Tunisia": "Tunisia", "Netherlands": "Netherlands",
    "Turkey": "Turkey", "United States": "United States",
    "Paraguay": "Paraguay", "Australia": "Australia",
}


def load_state(league):
    path = os.path.join(STATE_DIR, f"{league}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"last_trained_date": "2020-01-01", "trained_matches": 0, "total_correct": 0, "total_predicted": 0}


def save_state(league, state):
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(os.path.join(STATE_DIR, f"{league}.json"), "w") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def fetch_today_results(league_id, date_str, season: str = None):
    api_key = os.getenv("FOOTBALL_DATA_API_KEY")
    headers = {"X-Auth-Token": api_key}
    params = {"dateFrom": date_str, "dateTo": date_str}
    if season:
        params["season"] = season
    resp = requests.get(
        f"https://api.football-data.org/v4/competitions/{league_id}/matches",
        params=params, headers=headers, timeout=15,
    )
    if not resp.ok:
        print(f"API 오류 {resp.status_code}: {resp.text[:200]}")
        return []
    finished = [m for m in resp.json().get("matches", []) if m["status"] == "FINISHED"]
    return finished


def check_accuracy(finished, matches_df, fe, jinx_enc, ensemble, tf, poly_odds, blender, league):
    """
    당일 확정 경기에 대해 예측을 재현하고 실제 결과와 비교.
    각 경기의 (앙상블/Transformer/시장확률 예측, 실제 결과)를 블렌더 이력 로그에 남겨
    다음 fit() 호출 때 스태킹 가중치를 재학습하는 데 사용한다.
    """
    correct, total = 0, 0
    details = []
    today = datetime.now().strftime("%Y-%m-%d")

    RESULT_KO = {"HOME": "홈 승", "DRAW": "무승부", "AWAY": "원정 승"}
    pm = PolymarketScraper()

    for m in finished:
        home = m["homeTeam"]["name"]
        away = m["awayTeam"]["name"]
        ft = m["score"]["fullTime"]
        hg, ag = ft["home"], ft["away"]
        actual_key = "HOME" if hg > ag else ("AWAY" if ag > hg else "DRAW")
        actual = RESULT_KO[actual_key]

        try:
            row_odds = None
            if {"odds_home", "odds_draw", "odds_away"}.issubset(matches_df.columns):
                hit_row = matches_df[(matches_df["home_team"] == home) & (matches_df["away_team"] == away)]
                if not hit_row.empty:
                    r0 = hit_row.iloc[-1]
                    row_odds = {k: r0.get(k) for k in ("odds_home", "odds_draw", "odds_away")}
            feats = fe.build_match_features(matches_df, home, away, today,
                                            poly_odds=poly_odds, odds=row_odds)
            ep = ensemble.predict(feats)
            tf_probs = None
            if tf is not None:
                jf = jinx_enc.get_input_features(matches_df, home, away, today)
                jc = jinx_enc.compute_logit_correction(matches_df, home, away, today)
                tf_probs = tf.predict(feats, jf, jc)["probabilities"]

            # 시장 신호는 배당을 우선 사용한다.
            mkt_probs = odds_to_market_probs(
                row_odds["odds_home"], row_odds["odds_draw"], row_odds["odds_away"]
            ) if row_odds else None
            if mkt_probs is None:
                hc = poly_odds.get(home, 0)
                ac = poly_odds.get(away, 0)
                mkt_probs = pm.championship_to_match_prob(hc, ac) if (hc + ac) > 0 else None

            blend_result = blender.blend(ep["probabilities"], tf_probs, mkt_probs)
            pred = blend_result["prediction"]
            fp = blend_result["probabilities"]

            blender.log_result(
                today, league, home, away,
                ep["probabilities"], tf_probs, mkt_probs, actual_key,
            )

            hit = pred == actual
            if hit:
                correct += 1
            total += 1
            details.append({"home": home, "away": away, "score": f"{hg}-{ag}", "actual": actual, "pred": pred, "hit": hit, "conf": fp[pred]})
        except Exception:
            pass

    return correct, total, details


def incremental_train(league, matches_df, poly_odds):
    is_neutral = league in {"월드컵", "챔피언스리그"}
    fe = FeatureEngineer(n_form=5, is_neutral=is_neutral)
    jinx_enc = JinxEncoder(min_grade="C", use_model_only=True, neutral_venue=is_neutral)

    train_df = fe.build_training_dataset(matches_df, poly_odds=poly_odds if poly_odds else None)
    if len(train_df) < 10:
        return None, None

    ensemble = EnsemblePredictor(league=league)
    ens_result = ensemble.train(train_df)

    if league in TRANSFORMER_DISABLED_LEAGUES:
        return ens_result, None

    jinx_rows = []
    for _, row in train_df.iterrows():
        jf = jinx_enc.get_input_features(matches_df, row["home_team"], row["away_team"], row["date"])
        jinx_rows.append(jf)
    jinx_matrix = np.stack(jinx_rows)

    tf = TransformerPredictor(seq_len=10, league=league)
    try:
        tf.load()
        tf_result = tf.finetune(train_df, jinx_matrix, epochs=20, lr=5e-5)
    except Exception:
        tf_result = tf.train(train_df, jinx_matrix, epochs=40)

    return ens_result, tf_result


def main(league="월드컵"):
    today = datetime.now().strftime("%Y-%m-%d")
    state = load_state(league)
    comp_id = LEAGUE_IDS.get(league)

    print(f"[{today}] {league} 증분 학습 시작")

    # 1. 오늘 완료 경기 수집
    wc_season = "2026" if league in {"월드컵"} else None
    finished = fetch_today_results(comp_id, today, season=wc_season)
    print(f"완료 경기: {len(finished)}건")

    # 2. 캐시 갱신
    client = FootballDataClient()
    cache_path = os.path.join(DATA_DIR, f"{league}_matches.csv")
    new_df = client.get_matches(comp_id, season=wc_season)
    if not new_df.empty and os.path.exists(cache_path):
        existing = pd.read_csv(cache_path)
        merged = pd.concat([existing, new_df]).drop_duplicates(
            subset=["date", "home_team", "away_team"]
        ).sort_values("date").reset_index(drop=True)
        merged.to_csv(cache_path, index=False)
        matches_df = merged
    else:
        matches_df = pd.read_csv(cache_path)

    # 학습·예측 모두 배당을 쓰도록 붙인다(안 붙이면 배당 없는 모델로 덮어쓰게 된다).
    from app import with_odds
    matches_df = with_odds(matches_df, league)

    # 3. Polymarket
    poly_odds = {}
    if league in {"월드컵", "챔피언스리그"}:
        try:
            pm = PolymarketScraper()
            poly_odds = pm.fetch_championship_odds()
        except Exception:
            pass

    # 4. 적중률 확인 (학습 전 현재 모델 기준)
    is_neutral = league in {"월드컵", "챔피언스리그"}
    use_transformer = league not in TRANSFORMER_DISABLED_LEAGUES
    fe = FeatureEngineer(n_form=5, is_neutral=is_neutral)
    jinx_enc = JinxEncoder(min_grade="C", use_model_only=True, neutral_venue=is_neutral)
    ensemble = EnsemblePredictor(league=league)
    tf = TransformerPredictor(seq_len=10, league=league) if use_transformer else None
    blender = PredictionBlender()
    blender.load()
    correct, total, details = 0, 0, []
    try:
        ensemble.load()
        if tf is not None:
            tf.load()
        correct, total, details = check_accuracy(finished, matches_df, fe, jinx_enc, ensemble, tf, poly_odds, blender, league)
    except FileNotFoundError:
        pass

    # 5. 증분 학습
    print("증분 학습 중...")
    ens_result, tf_result = incremental_train(league, matches_df, poly_odds)

    # 5b. 블렌더(스태킹) 재학습 — 누적된 라벨 이력으로 결합 가중치 갱신
    blend_fit_result = blender.fit()

    # 6. 상태 업데이트
    state["last_trained_date"] = today
    state["trained_matches"] = state.get("trained_matches", 0) + len(finished)
    state["total_correct"] = state.get("total_correct", 0) + correct
    state["total_predicted"] = state.get("total_predicted", 0) + total
    save_state(league, state)

    # 7. 텔레그램 메시지 생성
    lines = []
    lines.append(f"🤖 토토예측기 — 일일 학습 리포트")
    lines.append(f"📅 {today}  |  {league}")
    lines.append("─" * 32)

    if details:
        lines.append(f"📊 오늘 경기 적중률: {correct}/{total} ({correct/total*100:.0f}%)")
        for d in details:
            icon = "✅" if d["hit"] else "❌"
            lines.append(f"  {icon} {d['home']} {d['score']} {d['away']}")
            lines.append(f"     예측:{d['pred']} | 실제:{d['actual']}")
        lines.append("")
    else:
        lines.append("오늘 완료 경기 없음")
        lines.append("")

    # 누적 적중률
    tp_total = state.get("total_predicted", 0)
    tc_total = state.get("total_correct", 0)
    if tp_total > 0:
        lines.append(f"📈 누적 적중률: {tc_total}/{tp_total} ({tc_total/tp_total*100:.1f}%)")

    if ens_result:
        lines.append(f"🔧 앙상블 재학습: {ens_result['accuracy']*100:.1f}%")
    if tf_result:
        lines.append(f"🔧 Transformer 파인튜닝: {tf_result['accuracy']*100:.1f}%")

    if blend_fit_result:
        lines.append(f"🧠 블렌더 스태킹 학습: 라벨 {blend_fit_result.get('total_labeled', 0)}건")
        if "no_market_oof_accuracy" in blend_fit_result:
            lines.append(f"   (시장확률 無) 워크포워드 정확도: {blend_fit_result['no_market_oof_accuracy']*100:.1f}%")
        if "with_market_oof_accuracy" in blend_fit_result:
            lines.append(f"   (시장확률 有) 워크포워드 정확도: {blend_fit_result['with_market_oof_accuracy']*100:.1f}%")

    lines.append(f"📦 누적 학습 경기: {state['trained_matches']}건")

    msg = "\n".join(lines)

    out_path = os.path.join(WORKDIR, f"output/train_report_{today}.txt")
    os.makedirs(os.path.join(WORKDIR, "output"), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(msg)

    print("\n" + "=" * 50)
    print("TELEGRAM_MESSAGE_START")
    print(msg)
    print("TELEGRAM_MESSAGE_END")
    print("=" * 50)
    return msg


if __name__ == "__main__":
    league = sys.argv[1] if len(sys.argv) > 1 else "월드컵"
    main(league)
