"""
MPS 가속 Transformer 예측 모델
구조:
  [팀 최근 N경기 시계열] → TransformerEncoder → CLS 토큰
  [징크스 피처]          → Linear projection
                            ↓ concat
                          Classifier head
                            ↓
                  logit + 징크스 보정값 → softmax → 확률
"""
import os
import math
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

from models.predictor import model_filename

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
RESULT_MAP = {"HOME": 0, "DRAW": 1, "AWAY": 2}
RESULT_LABEL = {0: "홈 승", 1: "무승부", 2: "원정 승"}
MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved")

# ── macOS OpenMP 충돌 회피 ───────────────────────────────────────
# XGBoost/LightGBM이 먼저 OpenMP 런타임(libomp)을 초기화한 뒤 같은 프로세스에서
# torch가 멀티스레드 연산(torch.tensor()의 텐서 복사 등)을 하면 스레드풀이
# _pthread_cond_wait 상태로 영구 정지한다. 앙상블 학습 직후 Transformer를 학습하는
# 경로에서 실제로 무한 대기가 재현됐다(월드컵은 Transformer를 껐던 탓에 드러나지 않았음).
# intra-op 스레드를 1로 두면 데드락이 사라지고, 데이터 규모가 작아 속도 손해도 없다.
torch.set_num_threads(1)


# ─────────────────────────────────────────────────────────────
#  데이터셋
# ─────────────────────────────────────────────────────────────

class MatchSequenceDataset(Dataset):
    """
    각 샘플: (seq, jinx, label)
    seq:  [seq_len, stat_dim]  — 최근 경기 통계 시퀀스
    jinx: [jinx_dim]           — 징크스 피처
    label: 0/1/2
    """
    def __init__(self, sequences, jinx_feats, labels):
        self.seq = torch.tensor(sequences, dtype=torch.float32)
        self.jinx = torch.tensor(jinx_feats, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.seq[idx], self.jinx[idx], self.labels[idx]


# ─────────────────────────────────────────────────────────────
#  모델 아키텍처
# ─────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 20, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class FootballTransformer(nn.Module):
    def __init__(
        self,
        stat_dim: int,
        jinx_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        num_classes: int = 3,
    ):
        super().__init__()
        # 통계 피처 임베딩
        self.stat_proj = nn.Linear(stat_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)

        # CLS 토큰
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Transformer Encoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # Pre-LN (학습 안정성)
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        # 징크스 피처 projection
        self.jinx_proj = nn.Sequential(
            nn.Linear(jinx_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 32),
        )

        # 최종 분류 헤드
        self.head = nn.Sequential(
            nn.LayerNorm(d_model + 32),
            nn.Linear(d_model + 32, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, seq, jinx):
        # seq: [B, T, stat_dim]
        B = seq.size(0)
        x = self.stat_proj(seq)          # [B, T, d_model]
        x = self.pos_enc(x)

        cls = self.cls_token.expand(B, 1, -1)  # [B, 1, d_model]
        x = torch.cat([cls, x], dim=1)         # [B, T+1, d_model]
        x = self.transformer(x)                 # [B, T+1, d_model]
        cls_out = x[:, 0]                       # [B, d_model]

        jinx_out = self.jinx_proj(jinx)         # [B, 32]
        combined = torch.cat([cls_out, jinx_out], dim=1)  # [B, d_model+32]
        return self.head(combined)              # [B, 3]  logits


# ─────────────────────────────────────────────────────────────
#  학습 / 추론 래퍼
# ─────────────────────────────────────────────────────────────

class TransformerPredictor:
    def __init__(self, seq_len: int = 10, league: str = None):
        self.seq_len = seq_len
        self.league = league
        self.model: FootballTransformer | None = None
        self.scaler_stat = StandardScaler()
        self.scaler_jinx = StandardScaler()
        self.stat_dim: int = 0
        self.jinx_dim: int = 0
        self.is_trained: bool = False
        os.makedirs(MODEL_DIR, exist_ok=True)

    @property
    def model_path(self) -> str:
        return os.path.join(MODEL_DIR, model_filename(self.league, prefix="transformer"))

    # ── 데이터 준비 ──────────────────────────────────────────

    def build_sequences(
        self,
        train_df: pd.DataFrame,
        jinx_matrix: np.ndarray,
        fit_scalers: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        train_df: build_training_dataset() 결과
        jinx_matrix: [n_samples, jinx_dim]
        fit_scalers: True=스케일러 새로 학습 (train 시), False=기존 스케일러 유지 (finetune 시)
        반환: (sequences, jinx_feats, labels) 각 [n_samples, ...]
        """
        exclude = {"match_id", "date", "home_team", "away_team", "result"}
        stat_cols = [c for c in train_df.columns if c not in exclude]
        self.stat_dim = len(stat_cols)
        self.jinx_dim = jinx_matrix.shape[1]

        df = train_df.reset_index(drop=True)
        stat_arr = df[stat_cols].fillna(0).astype(float).values
        labels = df["result"].map(RESULT_MAP).astype(int).values

        # 스케일링
        if fit_scalers:
            stat_arr = self.scaler_stat.fit_transform(stat_arr)
            jinx_scaled = self.scaler_jinx.fit_transform(jinx_matrix)
        else:
            stat_arr = self.scaler_stat.transform(stat_arr)
            jinx_scaled = self.scaler_jinx.transform(jinx_matrix)

        # 각 샘플에 대해 직전 seq_len 경기 통계를 시퀀스로 구성
        sequences = np.zeros((len(df), self.seq_len, self.stat_dim), dtype=np.float32)
        for i in range(len(df)):
            start = max(0, i - self.seq_len)
            chunk = stat_arr[start:i]
            if len(chunk) > 0:
                sequences[i, -len(chunk):] = chunk  # 뒤에서 채움 (최신이 마지막)

        return sequences, jinx_scaled.astype(np.float32), labels

    # ── 학습 ─────────────────────────────────────────────────

    def train(
        self,
        train_df: pd.DataFrame,
        jinx_matrix: np.ndarray,
        epochs: int = 60,
        batch_size: int = 32,
        lr: float = 3e-4,
        save: bool = True,
    ) -> dict:
        print(f"디바이스: {DEVICE}")
        seqs, jinx, labels = self.build_sequences(train_df, jinx_matrix, fit_scalers=True)

        # 시계열 데이터이므로 랜덤 분할 대신 시간순 분할 사용
        # (실제 운영은 항상 "과거로 미래를 예측"하므로, 검증도 동일한 방식이어야 정확도가 낙관적으로 부풀지 않는다)
        n = len(seqs)
        split_idx = max(1, int(n * 0.8))
        split_idx = min(split_idx, n - 1) if n > 1 else split_idx
        X_tr_s, X_val_s = seqs[:split_idx], seqs[split_idx:]
        X_tr_j, X_val_j = jinx[:split_idx], jinx[split_idx:]
        y_tr, y_val = labels[:split_idx], labels[split_idx:]

        tr_ds = MatchSequenceDataset(X_tr_s, X_tr_j, y_tr)
        val_ds = MatchSequenceDataset(X_val_s, X_val_j, y_val)
        tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
        val_dl = DataLoader(val_ds, batch_size=batch_size)

        self.model = FootballTransformer(
            stat_dim=self.stat_dim,
            jinx_dim=self.jinx_dim,
        ).to(DEVICE)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        best_val_acc = 0.0
        best_state = None

        for epoch in range(epochs):
            # ── Train ──
            self.model.train()
            train_loss = 0.0
            for seq_b, jinx_b, label_b in tr_dl:
                seq_b = seq_b.to(DEVICE)
                jinx_b = jinx_b.to(DEVICE)
                label_b = label_b.to(DEVICE)

                optimizer.zero_grad()
                logits = self.model(seq_b, jinx_b)
                loss = criterion(logits, label_b)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item()

            scheduler.step()

            # ── Validation ──
            if (epoch + 1) % 10 == 0:
                self.model.eval()
                preds, trues = [], []
                with torch.no_grad():
                    for seq_b, jinx_b, label_b in val_dl:
                        logits = self.model(seq_b.to(DEVICE), jinx_b.to(DEVICE))
                        preds.extend(logits.argmax(dim=1).cpu().tolist())
                        trues.extend(label_b.tolist())

                acc = accuracy_score(trues, preds)
                avg_loss = train_loss / len(tr_dl)
                print(f"  Epoch {epoch+1:3d}/{epochs} | loss={avg_loss:.4f} | val_acc={acc:.3f}")

                if acc > best_val_acc:
                    best_val_acc = acc
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

        if best_state:
            self.model.load_state_dict(best_state)

        # 최종 평가
        self.model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for seq_b, jinx_b, label_b in val_dl:
                logits = self.model(seq_b.to(DEVICE), jinx_b.to(DEVICE))
                preds.extend(logits.argmax(dim=1).cpu().tolist())
                trues.extend(label_b.tolist())

        acc = accuracy_score(trues, preds)
        report = classification_report(
            trues, preds, labels=[0, 1, 2], target_names=["홈승", "무승부", "원정승"], zero_division=0
        )

        self.is_trained = True
        if save:
            self.save()
        return {"accuracy": acc, "report": report, "device": str(DEVICE)}

    # ── 파인튜닝 (증분 학습) ──────────────────────────────────

    def finetune(
        self,
        train_df: pd.DataFrame,
        jinx_matrix: np.ndarray,
        epochs: int = 20,
        batch_size: int = 16,
        lr: float = 5e-5,
        save: bool = True,
    ) -> dict:
        """기존 모델 가중치를 유지하며 새 데이터로 추가 학습."""
        if not self.is_trained:
            raise RuntimeError("finetune 전에 load() 또는 train()을 먼저 실행하세요.")

        # 피처 차원 변경 감지 (변경 시 전체 재학습)
        new_stat_dim = len([c for c in train_df.columns
                            if c not in {"match_id", "date", "home_team", "away_team", "result"}])
        if self.stat_dim != new_stat_dim or self.jinx_dim != jinx_matrix.shape[1]:
            print(f"    피처 차원 변경 ({self.stat_dim}→{new_stat_dim}) → 전체 재초기화")
            return self.train(train_df, jinx_matrix, epochs=epochs * 2, batch_size=batch_size, lr=lr * 10, save=save)

        seqs, jinx, labels = self.build_sequences(train_df, jinx_matrix, fit_scalers=False)

        # 시계열 데이터이므로 랜덤 분할 대신 시간순 분할 사용
        n = len(seqs)
        split_idx = max(1, int(n * 0.8))
        split_idx = min(split_idx, n - 1) if n > 1 else split_idx
        X_tr_s, X_val_s = seqs[:split_idx], seqs[split_idx:]
        X_tr_j, X_val_j = jinx[:split_idx], jinx[split_idx:]
        y_tr, y_val = labels[:split_idx], labels[split_idx:]

        tr_ds = MatchSequenceDataset(X_tr_s, X_tr_j, y_tr)
        val_ds = MatchSequenceDataset(X_val_s, X_val_j, y_val)
        tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
        val_dl = DataLoader(val_ds, batch_size=batch_size)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

        for epoch in range(epochs):
            self.model.train()
            for seq_b, jinx_b, label_b in tr_dl:
                optimizer.zero_grad()
                logits = self.model(seq_b.to(DEVICE), jinx_b.to(DEVICE))
                loss = criterion(logits, label_b.to(DEVICE))
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

        # 최종 검증
        self.model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for seq_b, jinx_b, label_b in val_dl:
                logits = self.model(seq_b.to(DEVICE), jinx_b.to(DEVICE))
                preds.extend(logits.argmax(dim=1).cpu().tolist())
                trues.extend(label_b.tolist())

        acc = accuracy_score(trues, preds)
        report = classification_report(
            trues, preds, labels=[0, 1, 2], target_names=["홈승", "무승부", "원정승"], zero_division=0
        )

        if save:
            self.save()
        return {"accuracy": acc, "report": report, "device": str(DEVICE)}

    # ── 추론 ─────────────────────────────────────────────────

    def predict(
        self,
        stat_features: dict,
        jinx_features: np.ndarray,
        jinx_correction: dict,
        recent_seq: np.ndarray | None = None,
    ) -> dict:
        if not self.is_trained:
            self.load()

        # stat 피처 → 스케일링
        stat_cols_order = list(stat_features.keys())
        stat_vec = np.array([stat_features.get(k, 0.0) for k in stat_cols_order], dtype=np.float32)
        stat_vec = self.scaler_stat.transform(stat_vec.reshape(1, -1))

        # 시퀀스 구성 (추론 시는 단일 timestep 복제)
        if recent_seq is None:
            seq = np.zeros((1, self.seq_len, self.stat_dim), dtype=np.float32)
            seq[0, -1] = stat_vec[0, :self.stat_dim]
        else:
            seq = recent_seq[np.newaxis]

        jinx_scaled = self.scaler_jinx.transform(jinx_features.reshape(1, -1))

        self.model.eval()
        with torch.no_grad():
            logits = self.model(
                torch.tensor(seq).to(DEVICE),
                torch.tensor(jinx_scaled, dtype=torch.float32).to(DEVICE),
            )[0].cpu().numpy()  # [3]

        # 징크스 logit 보정 적용
        logits[0] += jinx_correction.get("home", 0.0)
        logits[1] += jinx_correction.get("draw", 0.0)
        logits[2] += jinx_correction.get("away", 0.0)

        probs = self._softmax(logits)

        # 무승부 보정: 실제 월드컵 무승부 비율(27.8%, 정규 시간 기준) 반영
        DRAW_CALIBRATION = 1.15
        probs[1] *= DRAW_CALIBRATION
        probs = probs / probs.sum()

        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])

        return {
            "prediction": RESULT_LABEL[pred_idx],
            "confidence": round(confidence * 100, 1),
            "probabilities": {
                "홈 승":   round(float(probs[0]) * 100, 1),
                "무승부":  round(float(probs[1]) * 100, 1),
                "원정 승": round(float(probs[2]) * 100, 1),
            },
            "confidence_tier": "HIGH" if confidence >= 0.60 else "MEDIUM" if confidence >= 0.45 else "LOW",
            "jinx_correction": jinx_correction,
            "device": str(DEVICE),
        }

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max())
        return e / e.sum()

    # ── 저장 / 로드 ───────────────────────────────────────────

    def save(self):
        path = self.model_path
        torch.save({
            "model_state": self.model.state_dict(),
            "scaler_stat": self.scaler_stat,
            "scaler_jinx": self.scaler_jinx,
            "stat_dim": self.stat_dim,
            "jinx_dim": self.jinx_dim,
            "seq_len": self.seq_len,
            "league": self.league,
        }, path)
        print(f"[저장] {path}")

    def load(self):
        path = self.model_path
        # 리그별 파일이 없으면 예전 단일 파일로 폴백한다.
        if not os.path.exists(path):
            legacy = os.path.join(MODEL_DIR, "transformer.pkl")
            if self.league and os.path.exists(legacy):
                path = legacy
            else:
                raise FileNotFoundError(
                    f"Transformer 모델 없음({os.path.basename(path)}). train 먼저 실행하세요."
                )
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.stat_dim = ckpt["stat_dim"]
        self.jinx_dim = ckpt["jinx_dim"]
        self.seq_len = ckpt["seq_len"]
        self.scaler_stat = ckpt["scaler_stat"]
        self.scaler_jinx = ckpt["scaler_jinx"]
        self.model = FootballTransformer(
            stat_dim=self.stat_dim,
            jinx_dim=self.jinx_dim,
        ).to(DEVICE)
        self.model.load_state_dict(ckpt["model_state"])
        self.is_trained = True
