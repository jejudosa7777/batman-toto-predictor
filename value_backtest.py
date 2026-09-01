"""
밸류벳 ROI 검증 — "모델이 시장보다 확률을 높게 본 경기"만 골라 실제 배당으로 베팅했을 때
장기 수익률이 플러스인지 확인한다.

적중률(argmax)은 베팅 지표로 부적절하다. 시장을 전체 적중률로 못 이겨도 특정 경기에서
모델 확률 > 시장 확률(밸류)이 실제 +EV라면 그것만 베팅하면 된다. 반대로 밸류벳이
마이너스면 조합 최적화기 같은 후속 작업은 손실을 복리로 굴리는 기계가 될 뿐이다.

입력: output/backtest_{league}_log.csv (워크포워드 백테스트가 남긴 앙상블/TF/시장 확률 + 실제 결과)
      data/processed/{league}_matches.csv + 과거 배당(with_odds)
블렌더 확률은 백테스트와 동일하게 워크포워드로 재구성한다(미래 라벨로 학습한 블렌더 사용 금지).

사용법: python value_backtest.py --league EPL
"""
import argparse
import os
import sys
import tempfile
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd

from analysis.blender import PredictionBlender, PROB_KEYS, RESULT_MAP

WORKDIR = os.path.dirname(__file__)
KEY_TO_RESULT = {"홈 승": "HOME", "무승부": "DRAW", "원정 승": "AWAY"}
RESULTS = ["HOME", "DRAW", "AWAY"]
ODDS_COL = {"HOME": "odds_home", "DRAW": "odds_draw", "AWAY": "odds_away"}
MKT_COL = {"HOME": "mkt_home", "DRAW": "mkt_draw", "AWAY": "mkt_away"}

BLENDER_REFIT_EVERY = 20   # backtest.py 와 동일: 20경기마다 블렌더 재학습
BETMAN_OVERROUND = 1.135   # 실측 베트맨 마진 중앙값(1.124~1.149)
KELLY_FRACTION = 0.25      # 분산을 줄이기 위한 부분 켈리
N_BOOTSTRAP = 2000


# ---------------------------------------------------------------------- #
# 데이터 준비
# ---------------------------------------------------------------------- #

def load_log_with_odds(league: str) -> pd.DataFrame:
    log_path = os.path.join(WORKDIR, "output", f"backtest_{league}_log.csv")
    if not os.path.exists(log_path):
        raise FileNotFoundError(f"백테스트 로그 없음: {log_path} — backtest.py 를 먼저 실행")
    log = pd.read_csv(log_path)
    log = log[log["actual"].isin(RESULT_MAP)].sort_values("date").reset_index(drop=True)

    from app import with_odds
    matches = pd.read_csv(os.path.join(WORKDIR, "data/processed", f"{league}_matches.csv"))
    matches = with_odds(matches, league)
    odds = matches[["date", "home_team", "away_team", "odds_home", "odds_draw", "odds_away"]]
    merged = log.merge(odds, on=["date", "home_team", "away_team"], how="left")
    merged = merged.dropna(subset=["odds_home", "odds_draw", "odds_away"]).reset_index(drop=True)
    print(f"[데이터] 로그 {len(log)}건 중 배당 매칭 {len(merged)}건")
    return merged


def walk_forward_blend(df: pd.DataFrame) -> pd.DataFrame:
    """
    backtest.py 와 같은 리듬(20경기마다 fit)으로 블렌더를 재구성해 각 경기의 블렌드 확률을 얻는다.
    i번째 경기는 i 이전 로그로만 학습된 블렌더가 예측한다.
    """
    blend_cols = {r: [] for r in RESULTS}
    with tempfile.TemporaryDirectory() as tmp:
        log_path = os.path.join(tmp, "log.csv")
        model_path = os.path.join(tmp, "blender.pkl")
        blender = PredictionBlender(log_path=log_path, model_path=model_path)
        for i, row in df.iterrows():
            if i > 0 and i % BLENDER_REFIT_EVERY == 0:
                df.iloc[:i].to_csv(log_path, index=False)
                blender.fit()
            ens = {"홈 승": row.ens_home * 100, "무승부": row.ens_draw * 100, "원정 승": row.ens_away * 100}
            tf = ({"홈 승": row.tf_home * 100, "무승부": row.tf_draw * 100, "원정 승": row.tf_away * 100}
                  if bool(row.has_tf) else None)
            mkt = {"poly_home_win": row.mkt_home, "poly_draw": row.mkt_draw, "poly_away_win": row.mkt_away}
            probs = blender.blend(ens, tf, mkt)["probabilities"]
            for k in PROB_KEYS:
                blend_cols[KEY_TO_RESULT[k]].append(probs[k] / 100)
    for r in RESULTS:
        df[f"blend_{r.lower()}"] = blend_cols[r]
    return df


def scale_to_overround(df: pd.DataFrame, target: float) -> pd.DataFrame:
    """해외 평균 배당(마진 5~7%)을 베트맨 마진 수준으로 깎아 국내 환경을 흉내낸다."""
    out = df.copy()
    inv = 1 / out["odds_home"] + 1 / out["odds_draw"] + 1 / out["odds_away"]
    for c in ("odds_home", "odds_draw", "odds_away"):
        out[c] = out[c] * inv / target
    return out


# ---------------------------------------------------------------------- #
# 전략 평가
# ---------------------------------------------------------------------- #

def evaluate(df: pd.DataFrame, bets: pd.DataFrame, label: str) -> dict:
    """
    bets: 각 행 = (경기 index, 베팅 결과 키, 베팅 금액). 균등 1단위 베팅 ROI와 부트스트랩 CI.
    """
    if bets.empty:
        return {"label": label, "n": 0}
    pnl = []
    for _, b in bets.iterrows():
        row = df.loc[b.idx]
        odds = row[ODDS_COL[b.pick]]
        won = row.actual == b.pick
        pnl.append(b.stake * (odds - 1) if won else -b.stake)
    pnl = np.array(pnl)
    stakes = bets["stake"].values
    roi = pnl.sum() / stakes.sum()
    hit = np.mean([df.loc[b.idx].actual == b.pick for _, b in bets.iterrows()])

    rng = np.random.default_rng(0)
    boot = []
    for _ in range(N_BOOTSTRAP):
        s = rng.integers(0, len(pnl), len(pnl))
        boot.append(pnl[s].sum() / stakes[s].sum())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"label": label, "n": len(bets), "hit": hit, "roi": roi, "ci_lo": lo, "ci_hi": hi,
            "p_pos": float(np.mean(np.array(boot) > 0))}


def pick_argmax(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    cols = [f"{prefix}_{r.lower()}" for r in RESULTS]
    picks = df[cols].values.argmax(axis=1)
    return pd.DataFrame({"idx": df.index, "pick": [RESULTS[p] for p in picks], "stake": 1.0})


def pick_value(df: pd.DataFrame, prefix: str, threshold: float, kelly: bool = False,
               only: list[str] | None = None) -> pd.DataFrame:
    """
    모델 확률 × 배당 - 1 = 기대수익(EV). EV ≥ threshold 인 (경기, 결과) 쌍에 베팅.
    한 경기에 여러 결과가 걸리면 EV 최대 하나만 택한다.
    """
    rows = []
    for i, row in df.iterrows():
        best = None
        for r in RESULTS:
            if only and r not in only:
                continue
            p = row[f"{prefix}_{r.lower()}"]
            o = row[ODDS_COL[r]]
            ev = p * o - 1
            if ev >= threshold and (best is None or ev > best[1]):
                best = (r, ev, p, o)
        if best is None:
            continue
        r, ev, p, o = best
        if kelly:
            b = o - 1
            f = max((p * b - (1 - p)) / b, 0) * KELLY_FRACTION
            if f <= 0:
                continue
            stake = f
        else:
            stake = 1.0
        rows.append({"idx": i, "pick": r, "stake": stake})
    return pd.DataFrame(rows, columns=["idx", "pick", "stake"])


def calibration_table(df: pd.DataFrame, prefix: str, bins=(0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01)) -> pd.DataFrame:
    """확률 구간별 예측 평균 vs 실제 적중률 — 모델이 과신하면 밸류벳은 허상이다."""
    recs = []
    for r in RESULTS:
        p = df[f"{prefix}_{r.lower()}"]
        y = (df["actual"] == r).astype(float)
        recs.append(pd.DataFrame({"p": p, "y": y}))
    allp = pd.concat(recs)
    allp["bin"] = pd.cut(allp["p"], bins)
    g = allp.groupby("bin", observed=True).agg(n=("y", "size"), pred=("p", "mean"), actual=("y", "mean"))
    g["gap"] = g["actual"] - g["pred"]
    return g


def fmt(res: dict) -> str:
    if res["n"] == 0:
        return f"  {res['label']:<34} 베팅 없음"
    return (f"  {res['label']:<34} n={res['n']:>4}  적중 {res['hit']*100:5.1f}%  "
            f"ROI {res['roi']*100:+6.1f}%  95%CI [{res['ci_lo']*100:+5.1f}, {res['ci_hi']*100:+5.1f}]  "
            f"P(ROI>0)={res['p_pos']*100:3.0f}%")


# ---------------------------------------------------------------------- #

def run(league: str):
    df = load_log_with_odds(league)
    df = walk_forward_blend(df)
    # 블렌더가 아직 학습되기 전(첫 20경기)은 고정가중치 예측이라 제외해도 되지만,
    # 운영에서도 그 구간을 거치므로 그대로 둔다.

    for scenario, data in (("해외 평균 배당 (마진 ~6%)", df),
                           (f"베트맨 마진 적용 (오버라운드 {BETMAN_OVERROUND})", scale_to_overround(df, BETMAN_OVERROUND))):
        print("\n" + "=" * 100)
        print(f"[{scenario}]  경기 {len(data)}건")
        print("=" * 100)

        print("\n■ 기준선 — 매 경기 argmax 단폴")
        print(fmt(evaluate(data, pick_argmax(data, "mkt"), "시장 최빈값(하우스 마진 측정)")))
        print(fmt(evaluate(data, pick_argmax(data, "blend"), "블렌더 최빈값")))
        print(fmt(evaluate(data, pick_argmax(data, "ens"), "앙상블 최빈값")))

        for prefix, name in (("blend", "블렌더"), ("ens", "앙상블"), ("tf", "Transformer")):
            print(f"\n■ 밸류벳 — {name} 확률 × 배당 - 1 ≥ 임계값")
            for t in (0.0, 0.05, 0.10, 0.15, 0.20):
                print(fmt(evaluate(data, pick_value(data, prefix, t), f"EV ≥ {t:.2f}")))

        print("\n■ 블렌더 밸류벳(EV≥0.05) 결과 유형별")
        for r in RESULTS:
            print(fmt(evaluate(data, pick_value(data, "blend", 0.05, only=[r]), f"{r} 만")))
        print(fmt(evaluate(data, pick_value(data, "blend", 0.05, only=["HOME", "AWAY"]), "무승부 제외")))

        print("\n■ 블렌더 밸류벳 + 부분 켈리(1/4) 자금배분")
        for t in (0.05, 0.10):
            print(fmt(evaluate(data, pick_value(data, "blend", t, kelly=True), f"EV ≥ {t:.2f} 켈리")))

    print("\n" + "=" * 100)
    print("[캘리브레이션] 예측 확률 구간별 실제 발생률 (gap>0 과소평가, gap<0 과신)")
    print("=" * 100)
    for prefix, name in (("mkt", "시장"), ("blend", "블렌더"), ("ens", "앙상블")):
        print(f"\n· {name}")
        print(calibration_table(df, prefix).round(3).to_string())

    out = os.path.join(WORKDIR, "output", f"value_backtest_{league}.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n[저장] {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="밸류벳 ROI 검증")
    ap.add_argument("--league", default="EPL")
    run(ap.parse_args().league)
