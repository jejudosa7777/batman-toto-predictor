"""
베트맨 프로토 승부식 당일 경기 예측 → 텔레그램용 메시지 생성

기존 버전은 월드컵 전용이었다. 회차 번호(gmTs=260074)와 국가대표 팀명 매핑이
하드코딩돼 있어서 대회가 끝나자 아무것도 예측하지 못했다.
이번 버전은 리그를 인자로 받고, 회차는 베트맨 API에서 자동으로 찾는다.

사용:
  python daily_predict.py                    # 기본 EPL
  python daily_predict.py --league 챔피언스리그
  python daily_predict.py --league EPL,챔피언스리그
  python daily_predict.py --only-new         # 새로 올라온 경기가 있을 때만 출력
"""
import sys, os, json, argparse, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from dotenv import load_dotenv
load_dotenv()

from scrapers.betman_api import wdl_games, current_gmts
from scrapers.team_names import map_teams
from scrapers.polymarket import PolymarketScraper
from analysis.feature_engineering import FeatureEngineer
from analysis.jinx_encoder import JinxEncoder
from analysis.blender import PredictionBlender, TRANSFORMER_DISABLED_LEAGUES, odds_to_market_probs
from models.predictor import EnsemblePredictor
from models.transformer_predictor import TransformerPredictor
from datetime import datetime

WORKDIR = os.path.dirname(os.path.abspath(__file__))
NEUTRAL_VENUES = {"월드컵", "챔피언스리그"}

# 경기가 없을 때 알림을 억제하기 위한 마커 (헤르메스 크론이 읽는다)
SILENT_MARKER = "[SILENT]"

# 이미 알린 경기를 기억해 같은 내용을 반복 통보하지 않는다.
# 회차 번호만 비교하면 회차 도중에 경기가 추가될 때 놓치므로,
# 베트맨의 경기 고유번호(matchSeq)를 회차별로 모아둔다.
ROUND_STATE_PATH = os.path.join(WORKDIR, "state", "notified_rounds.json")
# 오래된 회차까지 무한정 쌓이지 않도록 최근 것만 남긴다.
KEEP_ROUNDS = 12


def load_round_state() -> dict:
    try:
        with open(ROUND_STATE_PATH, encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def save_round_state(state: dict) -> None:
    # 회차 번호가 클수록 최신이다.
    if len(state) > KEEP_ROUNDS:
        keep = sorted(state, key=lambda k: int(k) if str(k).isdigit() else 0)[-KEEP_ROUNDS:]
        state = {k: state[k] for k in keep}
    os.makedirs(os.path.dirname(ROUND_STATE_PATH), exist_ok=True)
    tmp = ROUND_STATE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, ROUND_STATE_PATH)  # 중간에 죽어도 파일이 깨지지 않게


def load_league_assets(league: str):
    """리그별 과거 경기 데이터와 학습된 모델을 불러온다."""
    csv_path = os.path.join(WORKDIR, f"data/processed/{league}_matches.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"{league} 과거 데이터 없음({csv_path}). "
            f"먼저 `python app.py --mode train --league {league}` 실행 필요."
        )
    matches = pd.read_csv(csv_path)

    is_neutral = league in NEUTRAL_VENUES
    fe = FeatureEngineer(n_form=5, is_neutral=is_neutral)
    jinx_enc = JinxEncoder(min_grade="C", use_model_only=True, neutral_venue=is_neutral)

    ensemble = EnsemblePredictor(league=league)
    ensemble.load()

    tf_predictor = None
    if league not in TRANSFORMER_DISABLED_LEAGUES:
        try:
            tf_predictor = TransformerPredictor(seq_len=10, league=league)
            tf_predictor.load()
        except (FileNotFoundError, Exception):
            tf_predictor = None  # Transformer 없으면 앙상블만으로 진행

    blender = PredictionBlender()
    blender.load()

    return matches, fe, jinx_enc, ensemble, tf_predictor, blender, is_neutral


def predict_league(league: str, games: pd.DataFrame) -> tuple[list[str], int]:
    """한 리그의 경기들을 예측해 출력 줄과 예측 성공 건수를 돌려준다."""
    lines = []
    try:
        matches, fe, jinx_enc, ensemble, tf, blender, is_neutral = load_league_assets(league)
    except FileNotFoundError as e:
        return [f"⚠ {league}: {e}"], 0

    known_teams = sorted(set(matches["home_team"]) | set(matches["away_team"]))

    # 중립 경기장 리그만 Polymarket 우승 확률을 시장 신호로 쓴다.
    poly_odds, pm = {}, None
    if is_neutral:
        try:
            pm = PolymarketScraper()
            poly_odds = pm.fetch_championship_odds() or {}
        except Exception:
            poly_odds = {}

    today = datetime.now().strftime("%Y-%m-%d")
    done = 0

    for _, g in games.iterrows():
        home_ko, away_ko = g["home_ko"], g["away_ko"]
        # 대진이 아직 안 정해진 경기(예: '미정')는 건너뛴다.
        if not str(home_ko).strip() or "미정" in str(home_ko):
            continue

        home, away = map_teams(home_ko, away_ko, known_teams)
        if not home or not away:
            # 승격팀처럼 과거 데이터가 없는 팀은 예측 근거가 없다.
            lines.append(f"⚪ {home_ko} vs {away_ko}")
            lines.append("   과거 데이터 없음 (승격팀 등) — 예측 제외")
            lines.append("")
            continue

        oh, od, oa = g["odds_home"], g["odds_draw"], g["odds_away"]
        try:
            # 베트맨 배당을 학습 때와 같은 방식으로 피처에 넣는다.
            # 학습에 쓴 해외 배당과 마진이 다르지만, 피처 단계에서 오버라운드를
            # 제거해 정규화하므로 같은 척도로 비교된다.
            feats = fe.build_match_features(
                matches, home, away, today,
                poly_odds=poly_odds if poly_odds else None,
                odds={"odds_home": oh, "odds_draw": od, "odds_away": oa},
            )

            # 시장 신호는 베트맨 배당을 우선 쓴다. 해당 경기에 직접 매겨진 확률이라
            # 우승 확률에서 역산하는 Polymarket 값보다 정확하다.
            mkt_probs = odds_to_market_probs(oh, od, oa)
            if mkt_probs is None and poly_odds and pm is not None:
                hc, ac = poly_odds.get(home, 0.0), poly_odds.get(away, 0.0)
                if (hc + ac) > 0:
                    mkt_probs = pm.championship_to_match_prob(hc, ac)

            ens_pred = ensemble.predict(feats)

            tf_probs = None
            if tf is not None:
                jinx_feats = jinx_enc.get_input_features(matches, home, away, today)
                jinx_corr = jinx_enc.compute_logit_correction(matches, home, away, today)
                tf_probs = tf.predict(feats, jinx_feats, jinx_corr)["probabilities"]

            result = blender.blend(ens_pred["probabilities"], tf_probs, mkt_probs)
            fp = result["probabilities"]
            conf = result["confidence"]
            tier = "🔴" if conf >= 60 else "🟡" if conf >= 45 else "⚪"

            # 밸류벳: 모델 확률이 배당 내재확률보다 5%p 이상 높은 쪽
            def implied(x):
                return round(1 / x * 100, 1) if x and x > 1 else 0.0

            vals = []
            if oh and fp["홈 승"] - implied(oh) > 5:
                vals.append(f"홈 x{oh}")
            if od and fp["무승부"] - implied(od) > 5:
                vals.append(f"무 x{od}")
            if oa and fp["원정 승"] - implied(oa) > 5:
                vals.append(f"원정 x{oa}")

            kick = g["date"].strftime("%m/%d %H:%M") if pd.notna(g["date"]) else "-"
            lines.append(f"{tier} {home_ko} vs {away_ko} ({kick})")
            lines.append(f"   예측: {result['prediction']} ({conf}%)")
            lines.append(f"   배당: 홈 {oh} / 무 {od} / 원정 {oa}")
            lines.append(f"   모델: 홈 {fp['홈 승']}% 무 {fp['무승부']}% 원정 {fp['원정 승']}%")
            if vals:
                lines.append(f"   💰 밸류벳: {', '.join(vals)}")
            lines.append("")
            done += 1

        except Exception as e:
            lines.append(f"⚠ {home_ko} vs {away_ko}: 예측 실패 ({e})")
            lines.append("")

    return lines, done


def main(leagues: list[str], include_past: bool = False, only_new: bool = False,
         gmts: int = None) -> str:
    # 회차를 직접 지정하면(점검용) 그것을 쓰고, 아니면 진행 중인 회차를 찾는다.
    if gmts is None:
        gmts = current_gmts()
    if gmts is None:
        msg = f"{SILENT_MARKER} 베트맨에 판매 중인 승부식 회차가 없습니다."
        print(msg)
        return msg

    state = load_round_state() if only_new else {}
    round_key = str(gmts)
    already = set(state.get(round_key, []))

    all_lines, total = [], 0
    notified_seqs = set()

    for league in leagues:
        games = wdl_games(gmts, league=league, upcoming_only=not include_past)
        if games.empty:
            if not only_new:
                all_lines.append(f"· {league}: 이번 회차에 경기 없음")
                all_lines.append("")
            continue

        if only_new:
            # 이미 알린 경기는 빼고, 새로 올라온 것만 남긴다.
            games = games[~games["match_seq"].astype(str).isin(already)]
            if games.empty:
                continue

        notified_seqs |= set(games["match_seq"].astype(str))
        lines, done = predict_league(league, games)
        if lines:
            all_lines.append(f"【 {league} 】")
            all_lines.extend(lines)
        total += done

    if total == 0:
        # 예측할 경기가 없으면 조용히 넘어간다.
        # only_new 모드에서도, 예측은 못 했지만 확인은 한 경기를 기록해둬야
        # 매 실행마다 같은 경기를 다시 붙잡지 않는다.
        if only_new and notified_seqs:
            state[round_key] = sorted(already | notified_seqs)
            save_round_state(state)
        reason = "새로 올라온 경기 없음" if only_new else "예측 대상 경기가 없습니다"
        msg = f"{SILENT_MARKER} 이번 회차({gmts}) {reason}."
        print(msg)
        return msg

    title = "⚽ 토토예측기 — 새 경기 예측" if only_new else "⚽ 토토예측기 — 승무패 예측"
    header = [
        title,
        f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M')} | 베트맨 {gmts}회차",
        "─" * 32,
    ]
    footer = [
        "🔴 60%+  🟡 45~60%  ⚪ 45%미만",
        "💰 모델확률 > 배당 내재확률 +5%p",
    ]
    msg = "\n".join(header + all_lines + footer)

    out_dir = os.path.join(WORKDIR, "output")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"telegram_{datetime.now().strftime('%Y%m%d_%H%M')}.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(msg)

    print("=" * 50)
    print("TELEGRAM_MESSAGE_START")
    print(msg)
    print("TELEGRAM_MESSAGE_END")
    print("=" * 50)
    print(f"\n[저장] {out_path}")

    # 알림을 실제로 내보낸 뒤에 기록한다. 도중에 실패하면 다음 실행에서 다시 시도된다.
    if only_new:
        state[round_key] = sorted(already | notified_seqs)
        save_round_state(state)

    return msg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", default="EPL",
                    help="예측할 리그. 쉼표로 여러 개 (기본: EPL)")
    ap.add_argument("--include-past", action="store_true",
                    help="이미 시작한 경기도 포함(점검용). 운영에서는 쓰지 않는다.")
    ap.add_argument("--only-new", action="store_true",
                    help="아직 알리지 않은 경기가 있을 때만 출력(회차 갱신 감시용)")
    ap.add_argument("--reset-state", action="store_true",
                    help="알림 기록을 지운다(테스트용)")
    ap.add_argument("--gmts", type=int, default=None,
                    help="베트맨 회차를 직접 지정(점검용). 생략하면 진행 중인 회차를 찾는다.")
    args = ap.parse_args()

    if args.reset_state and os.path.exists(ROUND_STATE_PATH):
        os.remove(ROUND_STATE_PATH)
        print(f"[초기화] {ROUND_STATE_PATH} 삭제")

    main([x.strip() for x in args.league.split(",") if x.strip()],
         args.include_past, args.only_new, args.gmts)
