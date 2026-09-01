"""
예측 블렌더
- 기존: 앙상블/Transformer/시장확률을 하드코딩된 고정 가중치(0.5/0.3/0.2 등)로 평균.
  이 가중치는 daily_predict.py / daily_train.py / betman_predict.py / app.py 에
  제각각 다른 값으로 중복 구현되어 있어, 학습 리포트의 "적중률"이 실제 예측에
  쓰이는 로직과 어긋나는 문제가 있었다.
- 개선: 로지스틱 회귀 스태킹으로 최적 결합 가중치를 이력 데이터에서 직접 학습.
  라벨(확정 결과)이 충분히 쌓이기 전에는 기존과 동일한 고정 가중치로 폴백해
  콜드스타트에도 문제없이 동작한다.
- 무승부 보정도 고정 배수 대신, gap(홈-원정 확률차) → 실제 무승부율의
  isotonic 회귀로 학습해 데이터 기반으로 보정한다.
"""
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import accuracy_score

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "saved")
LOG_PATH = os.path.join(MODEL_DIR, "prediction_log.csv")
BLENDER_PATH = os.path.join(MODEL_DIR, "blender.pkl")

RESULT_MAP = {"HOME": 0, "DRAW": 1, "AWAY": 2}
RESULT_LABEL = {0: "홈 승", 1: "무승부", 2: "원정 승"}
PROB_KEYS = ["홈 승", "무승부", "원정 승"]
MKT_KEY_MAP = {"홈 승": "poly_home_win", "무승부": "poly_draw", "원정 승": "poly_away_win"}


def odds_to_market_probs(odds_home, odds_draw, odds_away) -> dict | None:
    """
    승/무/패 배당 → 블렌더가 받는 시장 확률 형식.

    배당은 시장이 실제 돈을 걸고 매긴 추정치라, 모델 피처로 한 번 넣는 것보다
    블렌더에 '시장 신호'로 따로 넣는 편이 낫다. 그래야 블렌더가 모델 예측과
    시장 예측의 결합 비중을 결과 이력에서 직접 학습한다.

    북메이커 마진(오버라운드)은 제거해 합이 1이 되게 맞춘다 — 그래야 마진이
    다른 소스(해외 평균 vs 베트맨)의 배당을 같은 척도로 쓸 수 있다.
    키 이름에 poly_가 붙은 건 Polymarket 시절 형식을 그대로 쓰기 때문이다.
    """
    try:
        o = [float(odds_home), float(odds_draw), float(odds_away)]
    except (TypeError, ValueError):
        return None
    if not all(v and v > 1.0 for v in o):
        return None
    raw = [1.0 / v for v in o]
    total = sum(raw)
    return {
        "poly_home_win": round(raw[0] / total, 4),
        "poly_draw": round(raw[1] / total, 4),
        "poly_away_win": round(raw[2] / total, 4),
    }

LOG_COLUMNS = [
    "date", "league", "home_team", "away_team",
    "ens_home", "ens_draw", "ens_away",
    "tf_home", "tf_draw", "tf_away", "has_tf",
    "mkt_home", "mkt_draw", "mkt_away", "has_market",
    "actual",
]

# Transformer를 아예 쓰지 않는 리그 — 데이터가 너무 적어(<100경기) 학습이
# 사실상 노이즈에 가까웠음(재학습해도 검증 정확도 40%대, 매치업이 달라져도
# 출력이 거의 동일). 데이터가 훨씬 많은 리그(EPL 등)에서는 계속 사용한다.
TRANSFORMER_DISABLED_LEAGUES = {"월드컵"}

# 라벨링된 이력이 이 값 이상 쌓여야 해당 서브셋(시장확률 유/무) 메타모델을 학습
MIN_SUBSET_SAMPLES = 20
# 워크포워드 OOF 계산 시 최소 학습 구간 / 재학습 간격
WALKFORWARD_MIN_TRAIN = 15
WALKFORWARD_STEP = 5

# 이력이 부족할 때 사용하는 기본(cold-start) 가중치 — 기존 하드코딩 값과 동일한 동작
DEFAULT_WEIGHTS_WITH_MARKET = {"ens": 0.58, "tf": 0.37, "mkt": 0.05}
DEFAULT_WEIGHTS_NO_MARKET = {"ens": 0.60, "tf": 0.40, "mkt": 0.0}

# 샘플이 MIN_SUBSET_SAMPLES를 막 넘긴 시점의 로지스틱 회귀는 여전히 분산이 크다.
# N=20에서 갑자기 100% 학습된 가중치로 전환하는 대신, 학습 데이터가 이 pseudo-count
# 만큼 더 쌓일 때까지 학습된 예측과 고정 가중치 예측을 N/(N+K) 비율로 섞는다
# (경험적 베이즈 축소/shrinkage). N이 커질수록 학습된 가중치 비중이 점점 커진다.
SHRINKAGE_PSEUDO_COUNT = 40


class PredictionBlender:
    """앙상블 + Transformer + 시장확률을 스태킹으로 결합하고, 결과가 쌓일수록 재학습."""

    def __init__(self, log_path: str | None = None, model_path: str | None = None):
        self.log_path = log_path or LOG_PATH
        self.model_path = model_path or BLENDER_PATH
        self.clf: LogisticRegression | None = None
        self.clf_no_market: LogisticRegression | None = None
        # Transformer 미사용(콩고DR/카보베르데 등 신규팀 급증, 데이터 부족 리그)
        # 서브셋 전용 메타모델 — 앙상블(+시장확률)만으로 학습
        self.clf_no_tf_market: LogisticRegression | None = None
        self.clf_no_tf_no_market: LogisticRegression | None = None
        self.draw_calibrator: IsotonicRegression | None = None
        self.is_trained = False
        # 각 서브모델이 학습된 샘플 수 — shrinkage 가중치 계산에 사용
        self.n_market_samples = 0
        self.n_no_market_samples = 0
        self.n_no_tf_market_samples = 0
        self.n_no_tf_no_market_samples = 0
        self.n_draw_samples = 0

    # ------------------------------------------------------------------ #
    # 이력 로그
    # ------------------------------------------------------------------ #

    def log_result(
        self,
        date: str, league: str, home_team: str, away_team: str,
        ens_probs: dict, tf_probs: dict | None, mkt_probs: dict | None, actual: str,
    ):
        """확정된 경기 결과와 각 모델의 예측을 이력 로그에 upsert. tf_probs=None이면 해당 리그가 Transformer 미사용임을 기록."""
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        row = {
            "date": date, "league": league,
            "home_team": home_team, "away_team": away_team,
            "ens_home": ens_probs["홈 승"] / 100, "ens_draw": ens_probs["무승부"] / 100,
            "ens_away": ens_probs["원정 승"] / 100,
            "tf_home": (tf_probs or {}).get("홈 승", 0.0) / 100,
            "tf_draw": (tf_probs or {}).get("무승부", 0.0) / 100,
            "tf_away": (tf_probs or {}).get("원정 승", 0.0) / 100,
            "has_tf": tf_probs is not None,
            "mkt_home": (mkt_probs or {}).get("poly_home_win", 0.0),
            "mkt_draw": (mkt_probs or {}).get("poly_draw", 0.0),
            "mkt_away": (mkt_probs or {}).get("poly_away_win", 0.0),
            "has_market": bool(mkt_probs),
            "actual": actual,
        }
        if os.path.exists(self.log_path):
            log_df = pd.read_csv(self.log_path)
            log_df = pd.concat([log_df, pd.DataFrame([row])], ignore_index=True)
        else:
            log_df = pd.DataFrame([row], columns=LOG_COLUMNS)

        log_df = log_df.drop_duplicates(
            subset=["date", "league", "home_team", "away_team"], keep="last"
        )
        log_df.to_csv(self.log_path, index=False)

    # ------------------------------------------------------------------ #
    # 메타모델 학습
    # ------------------------------------------------------------------ #

    @staticmethod
    def _safe_predict_proba(clf: LogisticRegression, X: np.ndarray) -> np.ndarray:
        """clf.classes_ 에 없는 클래스(예: 초기 데이터에 무승부가 없음)를 0으로 채워 [N,3] 반환."""
        proba = clf.predict_proba(X)
        full = np.zeros((len(X), 3))
        for i, c in enumerate(clf.classes_):
            full[:, int(c)] = proba[:, i]
        return full

    def _walk_forward_oof(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        시간순으로 정렬된 (X, y)에 대해, 각 시점까지의 과거 데이터로만 학습한
        모델이 다음 구간을 예측한 확률(out-of-fold)을 반환.
        랜덤 분할과 달리 실제 운영(과거→미래 예측) 상황을 그대로 재현한다.
        """
        n = len(X)
        oof = np.full((n, 3), np.nan)
        for start in range(WALKFORWARD_MIN_TRAIN, n, WALKFORWARD_STEP):
            end = min(start + WALKFORWARD_STEP, n)
            if len(np.unique(y[:start])) < 2:
                continue
            clf = LogisticRegression(max_iter=1000)
            clf.fit(X[:start], y[:start])
            oof[start:end] = self._safe_predict_proba(clf, X[start:end])
        return oof

    def fit(self) -> dict | None:
        """이력 로그에 쌓인 라벨링된 데이터로 스태킹 메타모델과 무승부 보정을 재학습."""
        if not os.path.exists(self.log_path):
            return None
        log_df = pd.read_csv(self.log_path)
        labeled = log_df[log_df["actual"].isin(RESULT_MAP.keys())].copy()
        if len(labeled) < MIN_SUBSET_SAMPLES:
            return None
        labeled = labeled.sort_values("date").reset_index(drop=True)
        labeled["has_market"] = labeled["has_market"].astype(bool)
        if "has_tf" not in labeled.columns:
            labeled["has_tf"] = True
        labeled["has_tf"] = labeled["has_tf"].astype(bool)

        result: dict = {"total_labeled": int(len(labeled))}
        oof_gaps, oof_draws = [], []

        def _fit_subset(subset: pd.DataFrame, cols: list, min_samples=MIN_SUBSET_SAMPLES):
            if len(subset) < min_samples:
                return None, 0, None
            X = subset[cols].values
            y = subset["actual"].map(RESULT_MAP).astype(int).values
            oof = self._walk_forward_oof(X, y)
            valid = ~np.isnan(oof[:, 0])
            acc = None
            if valid.sum() >= 5:
                acc = float(accuracy_score(y[valid], oof[valid].argmax(axis=1)))
                oof_gaps.append(np.abs(oof[valid, 0] - oof[valid, 2]))
                oof_draws.append((y[valid] == RESULT_MAP["DRAW"]).astype(float))
            clf = LogisticRegression(max_iter=1000)
            clf.fit(X, y)
            return clf, int(len(subset)), acc

        has_tf = labeled["has_tf"]
        has_mkt = labeled["has_market"]

        tf_cols = ["ens_home", "ens_draw", "ens_away", "tf_home", "tf_draw", "tf_away"]
        no_tf_cols = ["ens_home", "ens_draw", "ens_away"]
        mkt_cols = ["mkt_home", "mkt_draw", "mkt_away"]

        subsets = {
            "no_market": (labeled[has_tf & ~has_mkt], tf_cols, "clf_no_market", "n_no_market_samples"),
            "with_market": (labeled[has_tf & has_mkt], tf_cols + mkt_cols, "clf", "n_market_samples"),
            "no_tf_no_market": (labeled[~has_tf & ~has_mkt], no_tf_cols, "clf_no_tf_no_market", "n_no_tf_no_market_samples"),
            "no_tf_with_market": (labeled[~has_tf & has_mkt], no_tf_cols + mkt_cols, "clf_no_tf_market", "n_no_tf_market_samples"),
        }
        for name, (subset, cols, clf_attr, n_attr) in subsets.items():
            subset = subset.reset_index(drop=True)
            clf, n, acc = _fit_subset(subset, cols)
            if clf is not None:
                setattr(self, clf_attr, clf)
                setattr(self, n_attr, n)
                result[f"{name}_samples"] = n
                if acc is not None:
                    result[f"{name}_oof_accuracy"] = acc

        if oof_gaps:
            gaps = np.concatenate(oof_gaps)
            draws = np.concatenate(oof_draws)
            self.draw_calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            self.draw_calibrator.fit(gaps, draws)
            self.n_draw_samples = int(len(gaps))

        self.is_trained = any([
            self.clf is not None, self.clf_no_market is not None,
            self.clf_no_tf_market is not None, self.clf_no_tf_no_market is not None,
        ])
        if self.is_trained:
            self.save()
        return result

    # ------------------------------------------------------------------ #
    # 추론
    # ------------------------------------------------------------------ #

    def blend(self, ens_probs: dict, tf_probs: dict | None, mkt_probs: dict | None = None) -> dict:
        """
        학습된 메타모델이 있으면 스태킹 예측, 없으면 기본 고정 가중치로 폴백.
        tf_probs=None이면 Transformer 없이 앙상블(+시장확률)만으로 결합한다
        (데이터가 적어 Transformer가 노이즈에 가까운 리그용).
        반환: {"prediction", "confidence", "confidence_tier", "probabilities", "is_learned"}
        """
        has_market = bool(mkt_probs) and (
            mkt_probs.get("poly_home_win", 0) + mkt_probs.get("poly_away_win", 0) > 0
        )
        has_tf = tf_probs is not None
        x_ens = [ens_probs[k] / 100 for k in PROB_KEYS]
        x_ens_tf = x_ens + ([tf_probs[k] / 100 for k in PROB_KEYS] if has_tf else [])
        learned = False

        # 고정 가중치 예측은 항상 계산해둔다 — 학습된 메타모델이 있어도
        # shrinkage로 섞을 기준선(prior)이 필요하기 때문.
        if has_tf:
            w = DEFAULT_WEIGHTS_WITH_MARKET if has_market else DEFAULT_WEIGHTS_NO_MARKET
        else:
            # tf 몫을 걷어내고 ens/mkt 비율을 그대로 유지한 채 재정규화
            base = DEFAULT_WEIGHTS_WITH_MARKET if has_market else DEFAULT_WEIGHTS_NO_MARKET
            total = base["ens"] + base["mkt"]
            w = {"ens": base["ens"] / total, "tf": 0.0, "mkt": base["mkt"] / total}
        default_probs = {}
        for k in PROB_KEYS:
            v = ens_probs[k] * w["ens"]
            if has_tf:
                v += tf_probs[k] * w["tf"]
            if has_market:
                v += mkt_probs.get(MKT_KEY_MAP[k], 0.0) * 100 * w["mkt"]
            default_probs[k] = v

        learned_probs = None
        n_samples = 0
        if has_tf and has_market and self.clf is not None:
            x = x_ens_tf + [
                mkt_probs.get("poly_home_win", 0.0),
                mkt_probs.get("poly_draw", 0.0),
                mkt_probs.get("poly_away_win", 0.0),
            ]
            proba = self._safe_predict_proba(self.clf, np.array([x]))[0]
            learned_probs = {RESULT_LABEL[i]: proba[i] * 100 for i in range(3)}
            n_samples = self.n_market_samples
        elif has_tf and not has_market and self.clf_no_market is not None:
            proba = self._safe_predict_proba(self.clf_no_market, np.array([x_ens_tf]))[0]
            learned_probs = {RESULT_LABEL[i]: proba[i] * 100 for i in range(3)}
            n_samples = self.n_no_market_samples
        elif not has_tf and has_market and self.clf_no_tf_market is not None:
            x = x_ens + [
                mkt_probs.get("poly_home_win", 0.0),
                mkt_probs.get("poly_draw", 0.0),
                mkt_probs.get("poly_away_win", 0.0),
            ]
            proba = self._safe_predict_proba(self.clf_no_tf_market, np.array([x]))[0]
            learned_probs = {RESULT_LABEL[i]: proba[i] * 100 for i in range(3)}
            n_samples = self.n_no_tf_market_samples
        elif not has_tf and not has_market and self.clf_no_tf_no_market is not None:
            proba = self._safe_predict_proba(self.clf_no_tf_no_market, np.array([x_ens]))[0]
            learned_probs = {RESULT_LABEL[i]: proba[i] * 100 for i in range(3)}
            n_samples = self.n_no_tf_no_market_samples

        if learned_probs is not None:
            # N/(N+K) shrinkage: 라벨이 적을수록 고정 가중치(prior) 쪽으로,
            # 많이 쌓일수록 학습된 스태킹 쪽으로 서서히 이동한다.
            shrink_w = n_samples / (n_samples + SHRINKAGE_PSEUDO_COUNT)
            probs = {
                k: shrink_w * learned_probs[k] + (1 - shrink_w) * default_probs[k]
                for k in PROB_KEYS
            }
            learned = True
        else:
            probs = default_probs

        # 무승부 보정: 학습된 isotonic 보정이 있으면 shrinkage로 섞고, 없으면 고정 부스트
        gap = abs(probs["홈 승"] - probs["원정 승"])
        if gap < 5:
            fallback_boost = 2.0
        elif gap < 10:
            fallback_boost = 1.5
        elif gap < 20:
            fallback_boost = 1.2
        else:
            fallback_boost = 1.0
        fallback_draw = probs["무승부"] * fallback_boost

        if self.draw_calibrator is not None:
            calibrated_draw = float(self.draw_calibrator.predict([gap])[0]) * 100
            draw_shrink_w = self.n_draw_samples / (self.n_draw_samples + SHRINKAGE_PSEUDO_COUNT)
            probs["무승부"] = max(
                probs["무승부"],
                draw_shrink_w * calibrated_draw + (1 - draw_shrink_w) * fallback_draw,
            )
        else:
            probs["무승부"] = fallback_draw

        total = sum(probs.values())
        probs = {k: round(v / total * 100, 1) for k, v in probs.items()}

        pred = max(probs, key=probs.get)
        conf = probs[pred]
        return {
            "prediction": pred,
            "confidence": conf,
            "confidence_tier": "HIGH" if conf >= 60 else "MEDIUM" if conf >= 45 else "LOW",
            "probabilities": probs,
            "is_learned": learned,
        }

    # ------------------------------------------------------------------ #
    # 저장 / 로드
    # ------------------------------------------------------------------ #

    def save(self):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump({
                "clf": self.clf,
                "clf_no_market": self.clf_no_market,
                "clf_no_tf_market": self.clf_no_tf_market,
                "clf_no_tf_no_market": self.clf_no_tf_no_market,
                "draw_calibrator": self.draw_calibrator,
                "n_market_samples": self.n_market_samples,
                "n_no_market_samples": self.n_no_market_samples,
                "n_no_tf_market_samples": self.n_no_tf_market_samples,
                "n_no_tf_no_market_samples": self.n_no_tf_no_market_samples,
                "n_draw_samples": self.n_draw_samples,
            }, f)

    def load(self) -> bool:
        if not os.path.exists(self.model_path):
            return False
        with open(self.model_path, "rb") as f:
            data = pickle.load(f)
        self.clf = data.get("clf")
        self.clf_no_market = data.get("clf_no_market")
        self.clf_no_tf_market = data.get("clf_no_tf_market")
        self.clf_no_tf_no_market = data.get("clf_no_tf_no_market")
        self.draw_calibrator = data.get("draw_calibrator")
        self.n_market_samples = data.get("n_market_samples", 0)
        self.n_no_market_samples = data.get("n_no_market_samples", 0)
        self.n_no_tf_market_samples = data.get("n_no_tf_market_samples", 0)
        self.n_no_tf_no_market_samples = data.get("n_no_tf_no_market_samples", 0)
        self.n_draw_samples = data.get("n_draw_samples", 0)
        self.is_trained = any([
            self.clf is not None, self.clf_no_market is not None,
            self.clf_no_tf_market is not None, self.clf_no_tf_no_market is not None,
        ])
        return True
