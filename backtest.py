"""
워크포워드 백테스트
- 기존 검증(랜덤 분할 정확도, 일일 적중률 누적)은 실제 운영 상황(과거 데이터로
  미래 경기를 예측)을 온전히 재현하지 못했다.
- 이 스크립트는 과거 전체 경기를 시간순으로 재생하면서, 매 경기마다 "그 시점까지의
  데이터만" 사용해 학습/예측한 뒤 실제 결과와 비교해 진짜 적중률을 측정한다.
- 프로덕션에서 쓰는 models/saved/*.pkl, prediction_log.csv 는 건드리지 않는다
  (백테스트 전용 인메모리 모델 + 별도 로그 파일 사용).

사용법: python backtest.py --league 월드컵 --retrain-every 10 --warmup 40
"""
import argparse
import os
import sys
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd

from analysis.feature_engineering import FeatureEngineer
from analysis.jinx_encoder import JinxEncoder
from analysis.blender import PredictionBlender, TRANSFORMER_DISABLED_LEAGUES, odds_to_market_probs
from models.predictor import EnsemblePredictor
from models.transformer_predictor import TransformerPredictor

WORKDIR = os.path.dirname(__file__)
NEUTRAL_VENUES = {"월드컵", "챔피언스리그"}
RESULT_KEY = {"홈 승": "HOME", "무승부": "DRAW", "원정 승": "AWAY"}


def run_backtest(
    league: str, retrain_every: int = 10, warmup: int = 40, use_transformer: bool | None = None,
    n_estimators: int = 300, max_depth: int = 5, learning_rate: float = 0.05,
):
    if use_transformer is None:
        use_transformer = league not in TRANSFORMER_DISABLED_LEAGUES
    cache_path = os.path.join(WORKDIR, "data/processed", f"{league}_matches.csv")
    if not os.path.exists(cache_path):
        print(f"경기 데이터 없음: {cache_path}")
        return

    matches = pd.read_csv(cache_path).sort_values("date").reset_index(drop=True)
    # 학습과 동일하게 과거 배당을 붙인다(배당 없이 백테스트하면 실제 운영과 조건이 달라진다).
    from app import with_odds
    matches = with_odds(matches, league).sort_values("date").reset_index(drop=True)
    n = len(matches)
    if n <= warmup:
        print(f"경기 수 부족 ({n}건, warmup={warmup}) — 백테스트 불가")
        return

    is_neutral = league in NEUTRAL_VENUES
    fe = FeatureEngineer(n_form=5, is_neutral=is_neutral)
    jinx_enc = JinxEncoder(min_grade="C", use_model_only=True, neutral_venue=is_neutral)

    ensemble = EnsemblePredictor(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, league=league)
    tf = TransformerPredictor(seq_len=10, league=league)

    # 프로덕션 로그/모델과 완전히 분리된 백테스트 전용 블렌더
    out_dir = os.path.join(WORKDIR, "output")
    os.makedirs(out_dir, exist_ok=True)
    blender = PredictionBlender(
        log_path=os.path.join(out_dir, f"backtest_{league}_log.csv"),
        model_path=os.path.join(out_dir, f"backtest_{league}_blender.pkl"),
    )

    trained_once = False
    correct, total = 0, 0
    rows = []

    for idx in range(warmup, n):
        history = matches.iloc[:idx]

        if not trained_once or (idx - warmup) % retrain_every == 0:
            train_df = fe.build_training_dataset(history)
            if len(train_df) < 15:
                continue
            ensemble.train(train_df, save=False)
            if use_transformer:
                jinx_matrix = np.stack([
                    jinx_enc.get_input_features(history, r["home_team"], r["away_team"], r["date"])
                    for _, r in train_df.iterrows()
                ])
                tf.train(train_df, jinx_matrix, epochs=40, save=False)
            trained_once = True

        row = matches.iloc[idx]
        home, away, date, actual_key = row["home_team"], row["away_team"], row["date"], row["result"]

        try:
            row_odds = {k: row.get(k) for k in ("odds_home", "odds_draw", "odds_away")} \
                if "odds_home" in matches.columns else None
            feats = fe.build_match_features(history, home, away, date, odds=row_odds)
            ep = ensemble.predict(feats)
            tp_probs = None
            if use_transformer:
                jf = jinx_enc.get_input_features(history, home, away, date)
                jc = jinx_enc.compute_logit_correction(history, home, away, date)
                tp_probs = tf.predict(feats, jf, jc)["probabilities"]

            # 배당을 시장 신호로 함께 넣어 블렌더가 결합 비중을 학습하게 한다.
            mkt = odds_to_market_probs(row.get("odds_home"), row.get("odds_draw"),
                                       row.get("odds_away")) if row_odds else None
            result = blender.blend(ep["probabilities"], tp_probs, mkt)
            pred_key = RESULT_KEY[result["prediction"]]
            hit = pred_key == actual_key
            correct += int(hit)
            total += 1
            rows.append({
                "date": date, "home": home, "away": away,
                "pred": pred_key, "actual": actual_key, "hit": hit,
                "confidence": result["confidence"],
            })

            # 시장 신호(배당)도 함께 기록해야 블렌더가 그 비중을 학습할 수 있다.
            blender.log_result(date, league, home, away, ep["probabilities"], tp_probs, mkt, actual_key)
            if total % 20 == 0:
                blender.fit()
        except Exception:
            continue

    blender.fit()

    if total:
        print(f"\n[워크포워드 백테스트] {league} — {total}경기 중 {correct}건 적중 ({correct/total*100:.1f}%)")
    else:
        print("예측 가능한 경기가 없었습니다 (데이터 부족).")

    out_path = os.path.join(out_dir, f"backtest_{league}_detail.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[저장] {out_path}")
    return correct, total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="워크포워드 백테스트 (진짜 적중률 측정)")
    parser.add_argument("--league", default="월드컵")
    parser.add_argument("--retrain-every", type=int, default=10, help="N경기마다 모델 재학습")
    parser.add_argument("--warmup", type=int, default=40, help="첫 예측 전 최소 과거 경기 수")
    parser.add_argument("--transformer", dest="transformer", action="store_true", default=None, help="Transformer 강제 사용")
    parser.add_argument("--no-transformer", dest="transformer", action="store_false", help="Transformer 미사용 (리그 기본값 무시)")
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    args = parser.parse_args()
    run_backtest(
        args.league, args.retrain_every, args.warmup, use_transformer=args.transformer,
        n_estimators=args.n_estimators, max_depth=args.max_depth, learning_rate=args.learning_rate,
    )
