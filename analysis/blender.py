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

LOG_COLUMNS = [
    "date", "league", "home_team", "away_team",
    "ens_home", "ens_draw", "ens_away",
    "tf_home", "tf_draw", "tf_away",
    "mkt_home", "mkt_draw", "mkt_away", "has_market",
    "actual",
]

# 라벨링된 이력이 이 값 이상 쌓여야 해당 서브셋(시장확률 유/무) 메타모델을 학습
MIN_SUBSET_SAMPLES = 20
# 워크포워드 OOF 계산 시 최소 학습 구간 / 재학습 간격
WALKFORWARD_MIN_TRAIN = 15
WALKFORWARD_STEP = 5

# 이력이 부족할 때 사용하는 기본(cold-start) 가중치 — 기존 하드코딩 값과 동일한 동작
DEFAULT_WEIGHTS_WITH_MARKET = {"ens": 0.58, "tf": 0.37, "mkt": 0.05}
DEFAULT_WEIGHTS_NO_MARKET = {"ens": 0.60, "tf": 0.40, "mkt": 0.0}


class PredictionBlender:
    """앙상블 + Transformer + 시장확률을 스태킹으로 결합하고, 결과가 쌓일수록 재학습."""

    def __init__(self, log_path: str | None = None, model_path: str | None = None):
        self.log_path = log_path or LOG_PATH
        self.model_path = model_path or BLENDER_PATH
        self.clf: LogisticRegression | None = None
        self.clf_no_market: LogisticRegression | None = None
        self.draw_calibrator: IsotonicRegression | None = None
        self.is_trained = False

    # ------------------------------------------------------------------ #
    # 이력 로그
    # ------------------------------------------------------------------ #

    def log_result(
        self,
        date: str, league: str, home_team: str, away_team: str,
        ens_probs: dict, tf_probs: dict, mkt_probs: dict | None, actual: str,
    ):
        """확정된 경기 결과와 각 모델의 예측을 이력 로그에 upsert."""
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        row = {
            "date": date, "league": league,
            "home_team": home_team, "away_team": away_team,
            "ens_home": ens_probs["홈 승"] / 100, "ens_draw": ens_probs["무승부"] / 100,
            "ens_away": ens_probs["원정 승"] / 100,
            "tf_home": tf_probs["홈 승"] / 100, "tf_draw": tf_probs["무승부"] / 100,
            "tf_away": tf_probs["원정 승"] / 100,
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

        result: dict = {"total_labeled": int(len(labeled))}
        oof_gaps, oof_draws = [], []

        without_mkt = labeled[~labeled["has_market"]].reset_index(drop=True)
        with_mkt = labeled[labeled["has_market"]].reset_index(drop=True)

        if len(without_mkt) >= MIN_SUBSET_SAMPLES:
            cols = ["ens_home", "ens_draw", "ens_away", "tf_home", "tf_draw", "tf_away"]
            X = without_mkt[cols].values
            y = without_mkt["actual"].map(RESULT_MAP).astype(int).values
            oof = self._walk_forward_oof(X, y)
            valid = ~np.isnan(oof[:, 0])
            if valid.sum() >= 5:
                result["no_market_oof_accuracy"] = float(accuracy_score(y[valid], oof[valid].argmax(axis=1)))
                oof_gaps.append(np.abs(oof[valid, 0] - oof[valid, 2]))
                oof_draws.append((y[valid] == RESULT_MAP["DRAW"]).astype(float))
            result["no_market_samples"] = int(len(without_mkt))
            self.clf_no_market = LogisticRegression(max_iter=1000)
            self.clf_no_market.fit(X, y)

        if len(with_mkt) >= MIN_SUBSET_SAMPLES:
            cols = ["ens_home", "ens_draw", "ens_away", "tf_home", "tf_draw", "tf_away",
                    "mkt_home", "mkt_draw", "mkt_away"]
            X = with_mkt[cols].values
            y = with_mkt["actual"].map(RESULT_MAP).astype(int).values
            oof = self._walk_forward_oof(X, y)
            valid = ~np.isnan(oof[:, 0])
            if valid.sum() >= 5:
                result["with_market_oof_accuracy"] = float(accuracy_score(y[valid], oof[valid].argmax(axis=1)))
                oof_gaps.append(np.abs(oof[valid, 0] - oof[valid, 2]))
                oof_draws.append((y[valid] == RESULT_MAP["DRAW"]).astype(float))
            result["with_market_samples"] = int(len(with_mkt))
            self.clf = LogisticRegression(max_iter=1000)
            self.clf.fit(X, y)

        if oof_gaps:
            gaps = np.concatenate(oof_gaps)
            draws = np.concatenate(oof_draws)
            self.draw_calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            self.draw_calibrator.fit(gaps, draws)

        self.is_trained = self.clf is not None or self.clf_no_market is not None
        if self.is_trained:
            self.save()
        return result

    # ------------------------------------------------------------------ #
    # 추론
    # ------------------------------------------------------------------ #

    def blend(self, ens_probs: dict, tf_probs: dict, mkt_probs: dict | None = None) -> dict:
        """
        학습된 메타모델이 있으면 스태킹 예측, 없으면 기본 고정 가중치로 폴백.
        반환: {"prediction", "confidence", "confidence_tier", "probabilities", "is_learned"}
        """
        has_market = bool(mkt_probs) and (
            mkt_probs.get("poly_home_win", 0) + mkt_probs.get("poly_away_win", 0) > 0
        )
        x_ens_tf = [ens_probs[k] / 100 for k in PROB_KEYS] + [tf_probs[k] / 100 for k in PROB_KEYS]
        learned = False

        if has_market and self.clf is not None:
            x = x_ens_tf + [
                mkt_probs.get("poly_home_win", 0.0),
                mkt_probs.get("poly_draw", 0.0),
                mkt_probs.get("poly_away_win", 0.0),
            ]
            proba = self._safe_predict_proba(self.clf, np.array([x]))[0]
            probs = {RESULT_LABEL[i]: proba[i] * 100 for i in range(3)}
            learned = True
        elif not has_market and self.clf_no_market is not None:
            proba = self._safe_predict_proba(self.clf_no_market, np.array([x_ens_tf]))[0]
            probs = {RESULT_LABEL[i]: proba[i] * 100 for i in range(3)}
            learned = True
        else:
            w = DEFAULT_WEIGHTS_WITH_MARKET if has_market else DEFAULT_WEIGHTS_NO_MARKET
            probs = {}
            for k in PROB_KEYS:
                v = ens_probs[k] * w["ens"] + tf_probs[k] * w["tf"]
                if has_market:
                    v += mkt_probs.get(MKT_KEY_MAP[k], 0.0) * 100 * w["mkt"]
                probs[k] = v

        # 무승부 보정: 학습된 isotonic 보정이 있으면 사용, 없으면 기존 gap 기반 고정 부스트
        gap = abs(probs["홈 승"] - probs["원정 승"])
        if self.draw_calibrator is not None:
            calibrated_draw = float(self.draw_calibrator.predict([gap])[0]) * 100
            probs["무승부"] = max(probs["무승부"], calibrated_draw)
        else:
            if gap < 5:
                boost = 2.0
            elif gap < 10:
                boost = 1.5
            elif gap < 20:
                boost = 1.2
            else:
                boost = 1.0
            probs["무승부"] *= boost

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
                "draw_calibrator": self.draw_calibrator,
            }, f)

    def load(self) -> bool:
        if not os.path.exists(self.model_path):
            return False
        with open(self.model_path, "rb") as f:
            data = pickle.load(f)
        self.clf = data.get("clf")
        self.clf_no_market = data.get("clf_no_market")
        self.draw_calibrator = data.get("draw_calibrator")
        self.is_trained = self.clf is not None or self.clf_no_market is not None
        return True
