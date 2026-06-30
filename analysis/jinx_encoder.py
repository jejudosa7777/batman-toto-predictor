"""
징크스 피처 인코더
- A/B등급: Transformer 출력 logit 보정
- B/C등급: 입력 피처로 사용
"""
import json
import math
import numpy as np
import pandas as pd
from pathlib import Path

JINX_PATH = Path(__file__).parent.parent / "football_jinx_features_ko.json"

# 클리핑 상수 (파일 메타데이터 기준)
CLIP_PER_ENTRY = 0.06
CLIP_TOTAL = 0.15

# 자동 계산 가능한 카테고리 (데이터에서 직접 추출)
AUTO_CATEGORIES = {"empirical_pre_match", "tournament_motivation_context"}


class JinxEncoder:
    def __init__(self, min_grade: str = "C", use_model_only: bool = True, neutral_venue: bool = False):
        """
        min_grade: 이 등급 이상만 사용 ('A','B','C','D','E')
        use_model_only: use_in_model_default=True 항목만 사용
        """
        with open(JINX_PATH, encoding="utf-8") as f:
            raw = json.load(f)

        self.neutral_venue = neutral_venue
        grade_order = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
        min_idx = grade_order[min_grade]

        self.entries = [
            e for e in raw["entries"]
            if grade_order.get(e["evidence_grade"], 99) <= min_idx
            and (not use_model_only or e.get("use_in_model_default", False))
        ]
        self.n_features = len(self.entries)

        # 효과 인덱스 맵: entry id → {target → (direction, weight)}
        self._effect_map = {}
        for e in self.entries:
            self._effect_map[e["id"]] = {
                eff["target"]: (eff["direction"], eff.get("default_logit_weight", 0.0))
                for eff in e.get("effects", [])
            }

        # 시간 감쇠 반감기 (일)
        self._decay_halflife = 365.0

    # ------------------------------------------------------------------ #
    #  범용 징크스 피처 계산 (데이터로 자동 계산 가능한 것들)              #
    # ------------------------------------------------------------------ #

    def _compute_auto_features(
        self,
        matches: pd.DataFrame,
        home_team: str,
        away_team: str,
        match_date: str,
        extra_context: dict,
    ) -> np.ndarray:
        """
        entries 순서 그대로 0/1 또는 연속값 피처 벡터 반환.
        자동 계산이 불가능한 항목은 0으로 채움.
        """
        vec = np.zeros(self.n_features, dtype=np.float32)

        df_before = matches[matches["date"] < match_date]
        home_games = df_before[(df_before["home_team"] == home_team) | (df_before["away_team"] == home_team)]
        away_games = df_before[(df_before["home_team"] == away_team) | (df_before["away_team"] == away_team)]

        for i, entry in enumerate(self.entries):
            val = self._eval_entry(entry, home_team, away_team, match_date,
                                   home_games, away_games, df_before, extra_context)
            vec[i] = val

        return vec

    def _eval_entry(self, entry, home_team, away_team, match_date,
                    home_games, away_games, all_before, ctx) -> float:
        cat = entry["category"]
        ftype = entry["feature_type"]
        trigger = entry.get("trigger", "").lower()
        name = entry.get("name_ko", "")

        # ── 경험적 홈 어드밴티지 (중립 경기장이면 적용 안 함) ─────
        if "홈 어드밴티지" in name or "home advantage" in trigger:
            return 0.0 if self.neutral_venue else 1.0

        # ── 휴식일 관련 ──────────────────────────────────────────
        if "피로" in name or "연속 경기" in name or "fatigue" in trigger or "congestion" in trigger:
            home_rest = self._rest_days(home_games, home_team, match_date)
            away_rest = self._rest_days(away_games, away_team, match_date)
            if home_rest < 4:
                return 1.0 if "home" in entry.get("effects", [{}])[0].get("applies_to", "") else 0.5
            if away_rest < 4:
                return 0.5
            return 0.0

        # ── 연승/연패 모멘텀 ──────────────────────────────────────
        if "연승" in name or "winning streak" in trigger or "momentum" in trigger:
            streak = self._current_streak(home_games, home_team)
            return min(streak / 5.0, 1.0) if streak > 0 else 0.0

        if "연패" in name or "losing streak" in trigger:
            streak = self._current_streak(home_games, home_team, wins=False)
            return min(streak / 5.0, 1.0) if streak > 0 else 0.0

        # ── 무득점 연속 ───────────────────────────────────────────
        if "무득점" in name or "scoreless" in trigger or "clean sheet" in trigger:
            cs = self._clean_sheet_streak(away_games, away_team)
            return min(cs / 3.0, 1.0)

        # ── H2H 보기팀 ────────────────────────────────────────────
        if cat == "head_to_head_bogey" or "bogey" in trigger:
            h2h_rate = self._h2h_win_rate(all_before, home_team, away_team)
            return max(0.0, 0.5 - h2h_rate)  # 홈팀이 H2H 약할수록 1에 가까움

        # ── 원정 무패 ─────────────────────────────────────────────
        if "원정 무패" in name or "away unbeaten" in trigger:
            unbeaten = self._away_unbeaten(away_games, away_team)
            return min(unbeaten / 5.0, 1.0)

        # ── 대회 동기부여 / 강등권 / 우승 경쟁 ───────────────────
        if "강등" in name or "relegation" in trigger:
            return float(ctx.get("home_relegation_zone", 0))
        if "우승 경쟁" in name or "title race" in trigger:
            return float(ctx.get("home_title_race", 0))

        # ── 월드컵 개최국 ─────────────────────────────────────────
        if "개최국" in name or "host" in trigger:
            return float(ctx.get("is_host_nation", 0))

        # ── 무관중 ───────────────────────────────────────────────
        if "무관중" in name or "behind closed doors" in trigger:
            return float(ctx.get("no_crowd", 0))

        return 0.0

    # ── 헬퍼 메서드 ──────────────────────────────────────────────────── #

    def _rest_days(self, team_games: pd.DataFrame, team: str, match_date: str) -> int:
        if team_games.empty:
            return 7
        last = pd.to_datetime(team_games["date"].max())
        return (pd.to_datetime(match_date) - last).days

    def _current_streak(self, team_games: pd.DataFrame, team: str, wins: bool = True, n: int = 5) -> int:
        recent = team_games.sort_values("date").tail(n)
        streak = 0
        for _, row in recent.iloc[::-1].iterrows():
            is_home = row["home_team"] == team
            result = row["result"]
            won = (is_home and result == "HOME") or (not is_home and result == "AWAY")
            if wins and won:
                streak += 1
            elif not wins and not won and result != "DRAW":
                streak += 1
            else:
                break
        return streak

    def _clean_sheet_streak(self, team_games: pd.DataFrame, team: str, n: int = 5) -> int:
        recent = team_games.sort_values("date").tail(n)
        streak = 0
        for _, row in recent.iloc[::-1].iterrows():
            is_home = row["home_team"] == team
            conceded = row["away_score"] if is_home else row["home_score"]
            if conceded == 0:
                streak += 1
            else:
                break
        return streak

    def _h2h_win_rate(self, df: pd.DataFrame, home_team: str, away_team: str) -> float:
        h2h = df[
            ((df["home_team"] == home_team) & (df["away_team"] == away_team)) |
            ((df["home_team"] == away_team) & (df["away_team"] == home_team))
        ].tail(10)
        if len(h2h) == 0:
            return 0.5
        wins = (
            ((h2h["home_team"] == home_team) & (h2h["result"] == "HOME")).sum() +
            ((h2h["home_team"] == away_team) & (h2h["result"] == "AWAY")).sum()
        )
        return wins / len(h2h)

    def _away_unbeaten(self, team_games: pd.DataFrame, team: str, n: int = 5) -> int:
        away = team_games[team_games["away_team"] == team].sort_values("date").tail(n)
        streak = 0
        for _, row in away.iloc[::-1].iterrows():
            if row["result"] != "HOME":
                streak += 1
            else:
                break
        return streak

    # ------------------------------------------------------------------ #
    #  logit 보정값 계산 (A/B 등급만, Transformer 출력에 더함)             #
    # ------------------------------------------------------------------ #

    def compute_logit_correction(
        self,
        matches: pd.DataFrame,
        home_team: str,
        away_team: str,
        match_date: str,
        extra_context: dict = None,
    ) -> dict:
        """
        반환: {"home": float, "draw": float, "away": float}
        각 값은 Transformer logit에 더할 보정치 (클리핑 적용)
        """
        if extra_context is None:
            extra_context = {}

        # A/B 등급만 logit 보정에 사용
        ab_encoder = JinxEncoder(min_grade="B", use_model_only=True, neutral_venue=self.neutral_venue)
        vec = ab_encoder._compute_auto_features(matches, home_team, away_team, match_date, extra_context)

        correction = {"home": 0.0, "draw": 0.0, "away": 0.0}

        target_map = {
            "home_win": "home", "win": "home", "qualify_next_round": "home",
            "draw": "draw",
            "away_win": "away", "loss": "away",
        }

        for i, entry in enumerate(ab_encoder.entries):
            activation = vec[i]
            if activation == 0.0:
                continue
            for eff in entry.get("effects", []):
                raw_w = eff.get("default_logit_weight", 0.0)
                direction = eff.get("direction", "increase")
                w = raw_w if direction == "increase" else -abs(raw_w)
                w = np.clip(w * activation, -CLIP_PER_ENTRY, CLIP_PER_ENTRY)

                tgt_key = eff.get("target", "")
                applies = eff.get("applies_to", "subject_team")
                mapped = target_map.get(tgt_key)
                if mapped is None:
                    continue
                if "opponent" in applies:
                    mapped = {"home": "away", "away": "home"}.get(mapped, mapped)
                correction[mapped] += w

        # 전체 징크스 레이어 클리핑
        for k in correction:
            correction[k] = float(np.clip(correction[k], -CLIP_TOTAL, CLIP_TOTAL))

        return correction

    def get_input_features(
        self,
        matches: pd.DataFrame,
        home_team: str,
        away_team: str,
        match_date: str,
        extra_context: dict = None,
    ) -> np.ndarray:
        """Transformer 입력에 추가할 징크스 피처 벡터 (B/C등급)"""
        if extra_context is None:
            extra_context = {}
        return self._compute_auto_features(matches, home_team, away_team, match_date, extra_context)

    @property
    def feature_dim(self) -> int:
        return self.n_features
