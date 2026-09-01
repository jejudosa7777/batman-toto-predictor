"""
CLV 검증 — 베트맨 고정배당이 해외 샤프 마켓(핀나클 종가)과 얼마나 어긋나는지 재본다.

아이디어: 베트맨 배당은 회차 발매 시 고정되고 핀나클은 경기 직전까지 정보를 반영한다.
"핀나클 종가 확률 × 베트맨 배당 - 1"(CLV 기준 기대수익)이 플러스인 선택지가 충분히 있고,
그 값이 높은 순서대로 실현 ROI도 높아진다면 모델 없이도 edge가 있는 것이다.

입력: data/raw/betman_rounds_*.csv (과거 회차 전수, 결과 포함 — betman_api.fetch_games로 수집)
      data/raw/odds/{league}_{season}.csv (football-data.co.uk, PSCH/PSCD/PSCA = 핀나클 종가)
사용법: python clv_backtest.py --league EPL
"""
import argparse
import glob
import os
import sys
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd

from scrapers.team_names import to_english

WORKDIR = os.path.dirname(__file__)
LEAGUE_KO = {"EPL": "프리미어"}
RESULT_CODE = {0: "h", 1: "d", 2: "a"}   # 베트맨 gameResult: 0 홈승, 1 무, 2 원정승 (football-data FTR로 검증)
CLOSE_COLS = {"h": ("PSCH", "PPCH", "AvgCH"), "d": ("PSCD", "PPCD", "AvgCD"), "a": ("PSCA", "PPCA", "AvgCA")}


def load_betman(league: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(WORKDIR, "data/raw/betman_rounds_*.csv")))
    if not files:
        raise FileNotFoundError("베트맨 회차 캐시 없음 (data/raw/betman_rounds_*.csv)")
    bm = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    bm = bm[(bm["betTypNm"] == "승무패")
            & bm["leagueName"].astype(str).str.contains(LEAGUE_KO[league])
            & bm["gameResult"].notna()].copy()
    bm["kst"] = pd.to_datetime(bm["gameDate"], unit="ms", utc=True).dt.tz_convert("Asia/Seoul")
    bm["home"] = bm["homeName"].map(lambda s: to_english(str(s)))
    bm["away"] = bm["awayName"].map(lambda s: to_english(str(s)))
    return bm


def load_closing(league: str) -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in glob.glob(os.path.join(WORKDIR, "data/raw/odds", f"{league}_*.csv"))]
    fd = pd.concat(frames, ignore_index=True)
    fd["date"] = pd.to_datetime(fd["Date"], dayfirst=True, errors="coerce")
    fd["home"] = fd["HomeTeam"].map(lambda s: to_english(str(s)))
    fd["away"] = fd["AwayTeam"].map(lambda s: to_english(str(s)))
    return fd


def _first(row, keys):
    for k in keys:
        if k in row and pd.notna(row[k]):
            return float(row[k])
    return np.nan


def build_selections(bm: pd.DataFrame, fd: pd.DataFrame) -> pd.DataFrame:
    """경기 × {홈,무,원정} 선택지별로 베트맨 배당·핀나클 종가 확률·실제 결과를 나란히 놓는다."""
    rows, unmatched = [], 0
    for _, r in bm.iterrows():
        d = r["kst"].tz_localize(None).normalize()
        c = fd[(fd["home"] == r["home"]) & (fd["away"] == r["away"])
               & ((fd["date"] - d).abs() <= pd.Timedelta(days=1))]
        if c.empty:
            unmatched += 1
            continue
        f = c.iloc[0]
        bm_odds = {"h": r["winAllot"], "d": r["drawAllot"], "a": r["loseAllot"]}
        pc_odds = {k: _first(f, CLOSE_COLS[k]) for k in "hda"}
        if any(pd.isna(v) or v <= 1 for v in pc_odds.values()):
            unmatched += 1
            continue
        inv_b = np.array([1 / bm_odds[k] for k in "hda"])
        inv_c = np.array([1 / pc_odds[k] for k in "hda"])
        pb, pc = inv_b / inv_b.sum(), inv_c / inv_c.sum()
        actual = RESULT_CODE[int(r["gameResult"])]
        for i, k in enumerate("hda"):
            rows.append({
                "match": f"{r['home']} v {r['away']}", "kst": r["kst"], "gmTs": r["gmTs"], "pick": k,
                "bm_odds": bm_odds[k], "bm_p": pb[i], "pc_p": pc[i],
                "ev_close": pc[i] * bm_odds[k] - 1, "gap": pc[i] - pb[i],
                "bm_overround": inv_b.sum(), "pc_overround": inv_c.sum(),
                "won": int(actual == k),
            })
    print(f"[매칭] 베트맨 {len(bm)}경기 중 핀나클 종가 매칭 {len(bm) - unmatched}건")
    return pd.DataFrame(rows)


def roi_line(sub: pd.DataFrame, label: str) -> str:
    if sub.empty:
        return f"  {label:<30} 베팅 없음"
    pnl = np.where(sub["won"] == 1, sub["bm_odds"] - 1, -1.0)
    return (f"  {label:<30} n={len(sub):>4}  적중 {sub['won'].mean()*100:5.1f}%  "
            f"실현 ROI {pnl.mean()*100:+6.1f}%  핀나클기준 기대 ROI {sub['ev_close'].mean()*100:+6.1f}%")


def run(league: str):
    sel = build_selections(load_betman(league), load_closing(league))
    if sel.empty:
        print("분석할 선택지가 없습니다.")
        return
    n_match = sel["match"].nunique()
    print(f"\n오버라운드: 베트맨 {sel['bm_overround'].mean():.3f}  vs  핀나클 종가 {sel['pc_overround'].mean():.3f}")
    print(f"확률 격차 |핀나클-베트맨| 평균 {sel['gap'].abs().mean()*100:.1f}%p, 중앙값 {sel['gap'].abs().median()*100:.1f}%p, "
          f"최대 {sel['gap'].abs().max()*100:.1f}%p")
    print(f"핀나클 종가 기준 +EV 선택지: {(sel['ev_close'] > 0).sum()} / {len(sel)} "
          f"({(sel['ev_close'] > 0).mean()*100:.1f}%)")

    print(f"\n■ 전략별 ROI ({n_match}경기)")
    print(roi_line(sel, "전 선택지"))
    for k, name in (("h", "무조건 홈승"), ("d", "무조건 무승부"), ("a", "무조건 원정승")):
        print(roi_line(sel[sel["pick"] == k], name))
    print(roi_line(sel.loc[sel.groupby("match")["ev_close"].idxmax()], "경기당 CLV 최대 1개"))
    for t in (-0.10, -0.05, 0.0):
        print(roi_line(sel[sel["ev_close"] >= t], f"CLV 기대수익 ≥ {t:+.2f}"))

    print("\n■ CLV 4분위별 (단조 증가해야 CLV가 실제 신호)")
    sel["q"] = pd.qcut(sel["ev_close"], 4, labels=["Q1(낮음)", "Q2", "Q3", "Q4(높음)"])
    for q, g in sel.groupby("q", observed=True):
        print(roi_line(g, str(q)))

    print("\n■ 베트맨 배당 구간별 마진 배분 (핀나클 기준 기대 ROI가 얇은 구간이 있는가)")
    sel["bucket"] = pd.cut(sel["bm_odds"], [1, 1.3, 1.6, 2.0, 2.6, 3.5, 5, 100])
    for b, g in sel.groupby("bucket", observed=True):
        print(roi_line(g, str(b)))

    out = os.path.join(WORKDIR, "output", f"clv_{league}.csv")
    sel.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n[저장] {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="베트맨 vs 핀나클 종가 CLV 검증")
    ap.add_argument("--league", default="EPL")
    run(ap.parse_args().league)
