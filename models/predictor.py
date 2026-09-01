"""
앙상블 예측 모델
- XGBoost (기본 통계 피처)
- LightGBM (빠른 학습)
- LSTM (시계열 패턴) - 선택적
"""
import numpy as np
import pandas as pd
import pickle
import os
import re
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb
import lightgbm as lgb

RESULT_MAP = {"HOME": 0, "DRAW": 1, "AWAY": 2}
RESULT_LABEL = {0: "홈 승", 1: "무승부", 2: "원정 승"}
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "saved")


def model_filename(league: str = None, prefix: str = "ensemble", ext: str = "pkl") -> str:
    """
    리그별 모델 파일명을 만든다.
    league가 없으면 기존과 동일한 'ensemble.pkl'을 쓴다(하위 호환).
    리그명에 공백/슬래시가 섞여도 안전하도록 정리한다.
    """
    if not league:
        return f"{prefix}.{ext}"
    safe = re.sub(r"[^\w가-힣]+", "_", league).strip("_")
    return f"{prefix}_{safe}.{ext}"


class EnsemblePredictor:
    def __init__(self, n_estimators: int = 300, max_depth: int = 5, learning_rate: float = 0.05,
                 league: str = None):
        """
        n_estimators/max_depth: 데이터가 아주 적은 리그(월드컵 등, 수십 건)에서는
        기본값(300그루, depth 5)이 과적합되기 쉽다 — 백테스트로 확인하며 조절할 수
        있도록 생성자 파라미터로 뺐다. 기본값은 기존 동작과 동일.

        league: 리그별로 모델 파일을 분리 저장한다. 예전에는 리그를 바꿔 학습하면
        같은 ensemble.pkl을 덮어써서 직전 리그 모델이 사라졌다.
        """
        os.makedirs(MODEL_DIR, exist_ok=True)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.league = league
        self.xgb_model = None
        self.lgb_model = None
        self.feature_cols = None
        self.is_trained = False

    @property
    def model_path(self) -> str:
        return os.path.join(MODEL_DIR, model_filename(self.league))

    def _prepare(self, df: pd.DataFrame):
        df = df.dropna()
        df["label"] = df["result"].map(RESULT_MAP)
        df = df.dropna(subset=["label"])

        exclude = {"match_id", "date", "home_team", "away_team", "result", "label"}
        self.feature_cols = [c for c in df.columns if c not in exclude]

        X = df[self.feature_cols].astype(float).values
        y = df["label"].astype(int).values
        return X, y

    def train(self, df: pd.DataFrame, save: bool = True) -> dict:
        X, y = self._prepare(df)
        # 시계열 데이터이므로 랜덤 분할 대신 시간순 분할 사용
        # (실제 운영은 항상 "과거로 미래를 예측"하므로, 검증도 동일한 방식이어야 정확도가 낙관적으로 부풀지 않는다)
        split_idx = max(1, int(len(X) * 0.8))
        split_idx = min(split_idx, len(X) - 1) if len(X) > 1 else split_idx
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]

        # XGBoost
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth, learning_rate=self.learning_rate,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=42, n_jobs=1,
        )
        self.xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        # LightGBM
        self.lgb_model = lgb.LGBMClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth, learning_rate=self.learning_rate,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=1, verbose=-1,
        )
        self.lgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)])

        self.is_trained = True

        # 무승부 보정계수는 학습에 쓰지 않은 검증 구간에서 추정한다.
        # 검증 표본이 너무 적으면 노이즈가 커서 전체 구간으로 대체한다.
        if len(y_val) >= 30:
            self._draw_calibration = self._fit_draw_calibration(X_val, y_val)
        else:
            self._draw_calibration = self._fit_draw_calibration(X, y)

        if save:
            self.save()

        val_preds = self._ensemble_predict_proba(X_val).argmax(axis=1)
        acc = accuracy_score(y_val, val_preds)
        report = classification_report(
            y_val, val_preds, labels=[0, 1, 2], target_names=["홈승", "무승부", "원정승"], zero_division=0
        )
        return {
            "accuracy": acc,
            "report": report,
            "samples": len(X),
            "draw_calibration": self._draw_calibration,
        }

    def _ensemble_predict_proba(self, X: np.ndarray) -> np.ndarray:
        xgb_prob = self.xgb_model.predict_proba(X)
        lgb_prob = self.lgb_model.predict_proba(X)
        return (xgb_prob + lgb_prob) / 2

    # ML 모델은 구조적으로 무승부를 과소예측한다.
    # 예전에는 월드컵 무승부 비율(72경기 중 20경기 = 27.8%)에 맞춘 1.15를 모든 리그에
    # 그대로 썼지만, 리그마다 무승부 비율이 달라서 학습 데이터에서 직접 계산한다.
    DRAW_CALIBRATION = 1.15  # 계산 전 기본값(하위 호환)
    DRAW_CALIBRATION_CLIP = (0.8, 1.6)

    @property
    def draw_calibration(self) -> float:
        return getattr(self, "_draw_calibration", self.DRAW_CALIBRATION)

    def _fit_draw_calibration(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        실제 무승부 비율 ÷ 모델이 예측한 평균 무승부 확률.
        모델이 무승부를 과소예측할수록 1보다 큰 값이 나온다.
        """
        actual_draw_rate = float((y == 1).mean())
        pred_draw_mean = float(self._ensemble_predict_proba(X)[:, 1].mean())
        if pred_draw_mean <= 1e-6 or actual_draw_rate <= 0:
            return self.DRAW_CALIBRATION
        ratio = actual_draw_rate / pred_draw_mean
        lo, hi = self.DRAW_CALIBRATION_CLIP
        return float(np.clip(ratio, lo, hi))

    def predict(self, features: dict) -> dict:
        """단일 경기 예측"""
        if not self.is_trained:
            self.load()

        X = np.array([[features.get(col, 0.0) for col in self.feature_cols]])
        proba = self._ensemble_predict_proba(X)[0]

        # 무승부 보정: 학습 데이터에서 계산한 리그별 계수 사용
        proba[1] *= self.draw_calibration
        proba = proba / proba.sum()

        result_idx = int(np.argmax(proba))
        confidence = float(proba[result_idx])

        return {
            "prediction": RESULT_LABEL[result_idx],
            "confidence": round(confidence * 100, 1),
            "probabilities": {
                "홈 승": round(float(proba[0]) * 100, 1),
                "무승부": round(float(proba[1]) * 100, 1),
                "원정 승": round(float(proba[2]) * 100, 1),
            },
            "confidence_tier": self._tier(confidence),
        }

    def _tier(self, conf: float) -> str:
        if conf >= 0.60:
            return "HIGH"
        elif conf >= 0.45:
            return "MEDIUM"
        return "LOW"

    def save(self):
        with open(self.model_path, "wb") as f:
            pickle.dump({
                "xgb": self.xgb_model,
                "lgb": self.lgb_model,
                "features": self.feature_cols,
                "league": self.league,
                "draw_calibration": self.draw_calibration,
            }, f)

    def load(self):
        path = self.model_path
        # 리그별 파일이 없으면 예전 단일 파일(ensemble.pkl)로 폴백한다.
        if not os.path.exists(path):
            legacy = os.path.join(MODEL_DIR, "ensemble.pkl")
            if self.league and os.path.exists(legacy):
                path = legacy
            else:
                raise FileNotFoundError(
                    f"저장된 모델 없음({os.path.basename(path)}). "
                    f"--mode train --league {self.league or '리그명'} 을 먼저 실행하세요."
                )
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.xgb_model = data["xgb"]
        self.lgb_model = data["lgb"]
        self.feature_cols = data["features"]
        # 예전 피클에는 없는 키라 기본값으로 받는다.
        saved_cal = data.get("draw_calibration")
        if saved_cal:
            self._draw_calibration = saved_cal
        self.is_trained = True

    def feature_importance(self) -> pd.DataFrame:
        if not self.is_trained:
            return pd.DataFrame()
        xgb_imp = self.xgb_model.feature_importances_
        lgb_imp = self.lgb_model.feature_importances_
        avg_imp = (xgb_imp + lgb_imp) / 2
        return pd.DataFrame({
            "feature": self.feature_cols,
            "importance": avg_imp,
        }).sort_values("importance", ascending=False)
