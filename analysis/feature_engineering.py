"""
경기 예측을 위한 피처 엔지니어링
- 최근 N경기 폼
- 홈/원정 성적
- 득실 통계
- 헤드투헤드
- ELO 레이팅
- 휴식일
- 공격/수비 강도 지수
- 시즌 누적 순위
"""
import pandas as pd
import numpy as np
from datetime import datetime


class EloRating:
    """경기 결과 기반 ELO 레이팅 시스템"""

    def __init__(self, k: float = 32.0, home_advantage: float = 100.0):
        self.k = k
        self.home_advantage = home_advantage
        self.ratings: dict[str, float] = {}

    def get(self, team: str) -> float:
        return self.ratings.get(team, 1500.0)

    def expected(self, rating_a: float, rating_b: float) -> float:
        return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

    def update(self, home_team: str, away_team: str, result: str):
        r_home = self.get(home_team) + self.home_advantage
        r_away = self.get(away_team)

        exp_home = self.expected(r_home, r_away)
        exp_away = 1 - exp_home

        actual_home = {"HOME": 1.0, "DRAW": 0.5, "AWAY": 0.0}[result]
        actual_away = 1.0 - actual_home

        self.ratings[home_team] = self.get(home_team) + self.k * (actual_home - exp_home)
        self.ratings[away_team] = self.get(away_team) + self.k * (actual_away - exp_away)

    def build_history(self, matches: pd.DataFrame) -> pd.DataFrame:
        """경기 순서대로 ELO를 계산해 각 경기 시점 ELO를 기록"""
        records = []
        for _, row in matches.sort_values("date").iterrows():
            home, away = row["home_team"], row["away_team"]
            records.append({
                "match_id": row.get("match_id"),
                "date": row["date"],
                "home_team": home,
                "away_team": away,
                "home_elo_before": self.get(home),
                "away_elo_before": self.get(away),
            })
            self.update(home, away, row["result"])
        return pd.DataFrame(records)


class FeatureEngineer:
    def __init__(self, n_form: int = 5, is_neutral: bool = False):
        """
        is_neutral: 중립 경기장 리그(월드컵, 챔피언스리그)면 ELO의 홈 어드밴티지
        보너스(+100)를 0으로 둔다. "홈"이 실제 홈구장이 아니라 단순 대진표상
        먼저 나열된 팀일 뿐이라, 고정 홈 보정을 주면 홈 예측 편향이 생긴다.
        """
        self.n_form = n_form
        self.is_neutral = is_neutral
        self._elo_history: pd.DataFrame | None = None
        self._league_avg_gf: float = 1.5

    def _team_all_games(self, matches: pd.DataFrame, team: str, as_of_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """팀의 홈/원정 경기 DataFrame 반환 (날짜 기준 필터)"""
        df = matches[matches["date"] < as_of_date].copy()
        home = df[df["home_team"] == team].copy()
        away = df[df["away_team"] == team].copy()

        home["goals_for"] = home["home_score"]
        home["goals_against"] = home["away_score"]
        home["points"] = home["result"].map({"HOME": 3, "DRAW": 1, "AWAY": 0})

        away["goals_for"] = away["away_score"]
        away["goals_against"] = away["home_score"]
        away["points"] = away["result"].map({"AWAY": 3, "DRAW": 1, "HOME": 0})
        return home, away

    def compute_team_stats(self, matches: pd.DataFrame, team: str, as_of_date: str, prefix: str = "home") -> dict:
        """최근 N경기 폼 통계"""
        home, away = self._team_all_games(matches, team, as_of_date)
        all_games = pd.concat([home, away]).sort_values("date").tail(self.n_form)

        if len(all_games) == 0:
            return self._empty_stats(prefix)

        return {
            f"{prefix}_form_pts": all_games["points"].mean(),
            f"{prefix}_form_gf": all_games["goals_for"].mean(),
            f"{prefix}_form_ga": all_games["goals_against"].mean(),
            f"{prefix}_form_gd": (all_games["goals_for"] - all_games["goals_against"]).mean(),
            f"{prefix}_win_rate": (all_games["points"] == 3).mean(),
            f"{prefix}_draw_rate": (all_games["points"] == 1).mean(),
            f"{prefix}_loss_rate": (all_games["points"] == 0).mean(),
            f"{prefix}_home_form": self._venue_form(home, n=self.n_form),
            f"{prefix}_away_form": self._venue_form(away, n=self.n_form),
        }

    def compute_rest_days(self, matches: pd.DataFrame, team: str, match_date: str, prefix: str = "home") -> dict:
        """마지막 경기 이후 휴식일 수"""
        df = matches[matches["date"] < match_date]
        team_games = df[(df["home_team"] == team) | (df["away_team"] == team)]
        if team_games.empty:
            return {f"{prefix}_rest_days": 7}  # 기본값

        last_date = pd.to_datetime(team_games["date"].max())
        current_date = pd.to_datetime(match_date)
        rest = (current_date - last_date).days
        return {f"{prefix}_rest_days": min(rest, 21)}  # 21일 이상은 동일 취급

    def compute_attack_defense_strength(self, matches: pd.DataFrame, team: str, as_of_date: str, prefix: str = "home") -> dict:
        """리그 평균 대비 공격/수비 강도"""
        df = matches[matches["date"] < as_of_date]
        if df.empty:
            return {f"{prefix}_attack_str": 1.0, f"{prefix}_defense_str": 1.0}

        league_avg_gf = df["home_score"].mean() if df["home_score"].notna().any() else 1.5

        home, away = self._team_all_games(matches, team, as_of_date)
        all_games = pd.concat([home, away]).sort_values("date").tail(self.n_form * 2)

        if len(all_games) == 0 or league_avg_gf == 0:
            return {f"{prefix}_attack_str": 1.0, f"{prefix}_defense_str": 1.0}

        avg_gf = all_games["goals_for"].mean()
        avg_ga = all_games["goals_against"].mean()

        return {
            f"{prefix}_attack_str": round(avg_gf / league_avg_gf, 4),
            f"{prefix}_defense_str": round(avg_ga / league_avg_gf, 4),
        }

    def compute_season_position(self, matches: pd.DataFrame, team: str, as_of_date: str, prefix: str = "home") -> dict:
        """해당 시점의 리그 순위 및 포인트"""
        df = matches[matches["date"] < as_of_date].copy()
        if df.empty:
            return {f"{prefix}_season_pts": 0, f"{prefix}_season_pos": 10}

        # set()의 순회 순서는 해시 시드에 따라 프로세스마다 달라진다. 정렬해두지
        # 않으면 아래 순위 동점자 처리(sorted의 stable tie-break)가 실행할 때마다
        # 바뀌어 학습/백테스트 결과가 재현되지 않는다.
        teams = sorted(set(df["home_team"]) | set(df["away_team"]))
        pts_map = {t: 0 for t in teams}
        gd_map = {t: 0 for t in teams}
        played_map = {t: 0 for t in teams}

        for _, row in df.iterrows():
            h, a = row["home_team"], row["away_team"]
            gd = row["home_score"] - row["away_score"]
            played_map[h] += 1
            played_map[a] += 1
            gd_map[h] += gd
            gd_map[a] -= gd
            if row["result"] == "HOME":
                pts_map[h] += 3
            elif row["result"] == "AWAY":
                pts_map[a] += 3
            else:
                pts_map[h] += 1
                pts_map[a] += 1

        sorted_teams = sorted(teams, key=lambda t: (pts_map[t], gd_map[t]), reverse=True)
        position = sorted_teams.index(team) + 1 if team in sorted_teams else len(teams)
        n_teams = len(teams)

        return {
            f"{prefix}_season_pts": pts_map.get(team, 0),
            f"{prefix}_season_pos": position,
            f"{prefix}_season_pos_pct": round(1 - (position - 1) / max(n_teams - 1, 1), 4),
            f"{prefix}_season_gd": gd_map.get(team, 0),
            f"{prefix}_season_played": played_map.get(team, 0),
        }

    def compute_elo(self, elo_history: pd.DataFrame, home_team: str, away_team: str, match_date: str) -> dict:
        """해당 경기 직전 ELO 레이팅"""
        if elo_history is None or elo_history.empty:
            return {"home_elo": 1500.0, "away_elo": 1500.0, "elo_diff": 0.0}

        before = elo_history[elo_history["date"] < match_date]
        home_rows = before[before["home_team"] == home_team]
        away_rows = before[before["away_team"] == away_team]

        home_elo = home_rows["home_elo_before"].iloc[-1] if not home_rows.empty else 1500.0
        away_elo = away_rows["away_elo_before"].iloc[-1] if not away_rows.empty else 1500.0

        return {
            "home_elo": round(home_elo, 1),
            "away_elo": round(away_elo, 1),
            "elo_diff": round(home_elo - away_elo, 1),
        }

    def _venue_form(self, df: pd.DataFrame, n: int) -> float:
        recent = df.sort_values("date").tail(n)
        if len(recent) == 0:
            return 0.0
        return recent["points"].mean()

    def _empty_stats(self, prefix: str) -> dict:
        keys = ["form_pts", "form_gf", "form_ga", "form_gd",
                "win_rate", "draw_rate", "loss_rate", "home_form", "away_form"]
        return {f"{prefix}_{k}": 0.0 for k in keys}

    def compute_h2h(self, matches: pd.DataFrame, home_team: str, away_team: str, as_of_date: str) -> dict:
        """헤드투헤드 통계"""
        df = matches[matches["date"] < as_of_date]
        h2h = df[
            ((df["home_team"] == home_team) & (df["away_team"] == away_team)) |
            ((df["home_team"] == away_team) & (df["away_team"] == home_team))
        ].tail(10)

        if len(h2h) == 0:
            return {"h2h_home_wins": 0.33, "h2h_draws": 0.33, "h2h_away_wins": 0.33, "h2h_count": 0}

        home_wins = (
            ((h2h["home_team"] == home_team) & (h2h["result"] == "HOME")).sum() +
            ((h2h["home_team"] == away_team) & (h2h["result"] == "AWAY")).sum()
        )
        draws = (h2h["result"] == "DRAW").sum()
        away_wins = len(h2h) - home_wins - draws
        n = len(h2h)
        return {
            "h2h_home_wins": home_wins / n,
            "h2h_draws": draws / n,
            "h2h_away_wins": away_wins / n,
            "h2h_count": n,
        }

    # 배당이 없을 때 채울 중립값. EPL 장기 평균(홈 43% / 무 26% / 원정 31%)에 가깝게 둔다.
    NEUTRAL_ODDS_PROB = {"home": 0.43, "draw": 0.26, "away": 0.31}

    @staticmethod
    def odds_to_features(odds_home: float, odds_draw: float, odds_away: float) -> dict:
        """
        배당 → 모델 피처.

        배당을 그대로 넣지 않고 내재확률로 바꾼 뒤 합이 1이 되게 정규화한다.
        북메이커마다 마진(오버라운드)이 다르기 때문이다. 예를 들어 학습에 쓴
        해외 평균 배당은 마진이 3~5%인데 베트맨은 12% 안팎이라, 원시 배당을 그대로
        쓰면 학습 때와 예측 때 값의 척도가 어긋난다. 정규화하면 그 차이가 상쇄된다.

        오버라운드 자체는 피처로 쓰지 않는다. 실측해 보니 학습용 해외 평균 배당은
        1.049~1.073, 베트맨은 1.124~1.149로 **범위가 전혀 겹치지 않았다**.
        피처로 넣었더니 중요도 1위를 차지하면서, 예측 때는 학습에서 본 적 없는
        값이 들어가는 분포 불일치를 만들었다. 예측력도 없는 값이라 뺀다.
        """
        f = {}
        try:
            o = [float(odds_home), float(odds_draw), float(odds_away)]
        except (TypeError, ValueError):
            o = []

        if len(o) == 3 and all(pd.notna(v) and v > 1.0 for v in o):
            raw = [1.0 / v for v in o]
            probs = [v / sum(raw) for v in raw]
            f["odds_prob_home"] = round(probs[0], 4)
            f["odds_prob_draw"] = round(probs[1], 4)
            f["odds_prob_away"] = round(probs[2], 4)
            # 홈/원정 우열을 한 축으로 압축(무승부에 영향받지 않는 상대 강도)
            f["odds_logratio"] = round(float(np.log(probs[0] / probs[2])), 4) if probs[2] > 0 else 0.0
            f["odds_available"] = 1
        else:
            n = FeatureEngineer.NEUTRAL_ODDS_PROB
            f["odds_prob_home"] = n["home"]
            f["odds_prob_draw"] = n["draw"]
            f["odds_prob_away"] = n["away"]
            f["odds_logratio"] = 0.0
            # 배당이 없어서 중립값을 넣었다는 표시. 모델이 이 행을 구분할 수 있게 한다.
            f["odds_available"] = 0
        return f

    def build_match_features(
        self,
        matches: pd.DataFrame,
        home_team: str,
        away_team: str,
        match_date: str,
        elo_history: pd.DataFrame | None = None,
        poly_odds: dict | None = None,
        odds: dict | None = None,
    ) -> dict:
        """단일 경기에 대한 전체 피처 딕셔너리 생성"""
        features = {}

        # 학습(build_training_dataset)에서는 실제 시점별 ELO 이력을 넘겨주지만,
        # 추론 시 elo_history를 안 넘기면 지금까지 이 함수는 항상 1500/1500/0
        # 이라는 상수만 반환했다 (학습-추론 피처 불일치). 매번 새로 계산해
        # 학습 때와 동일하게 실제 ELO 값이 들어가도록 한다.
        if elo_history is None:
            elo_history = EloRating(home_advantage=0.0 if self.is_neutral else 100.0).build_history(matches)

        features.update(self.compute_team_stats(matches, home_team, match_date, "home"))
        features.update(self.compute_team_stats(matches, away_team, match_date, "away"))
        features.update(self.compute_rest_days(matches, home_team, match_date, "home"))
        features.update(self.compute_rest_days(matches, away_team, match_date, "away"))
        features.update(self.compute_attack_defense_strength(matches, home_team, match_date, "home"))
        features.update(self.compute_attack_defense_strength(matches, away_team, match_date, "away"))
        features.update(self.compute_season_position(matches, home_team, match_date, "home"))
        features.update(self.compute_season_position(matches, away_team, match_date, "away"))
        features.update(self.compute_h2h(matches, home_team, away_team, match_date))
        features.update(self.compute_elo(elo_history, home_team, away_team, match_date))

        # Polymarket 우승 확률 피처
        if poly_odds:
            home_champ = poly_odds.get(home_team, 0.0)
            away_champ = poly_odds.get(away_team, 0.0)
            features["poly_home_champ"] = home_champ
            features["poly_away_champ"] = away_champ
            features["poly_champ_diff"] = home_champ - away_champ
            # 시장 내재 경기 승리 확률 (상대 강도 비율)
            total = home_champ + away_champ
            if total > 0:
                features["poly_home_win_implied"] = round(home_champ / total * 0.72, 4)
                features["poly_away_win_implied"] = round(away_champ / total * 0.72, 4)
            else:
                features["poly_home_win_implied"] = 0.36
                features["poly_away_win_implied"] = 0.36
        else:
            features["poly_home_champ"] = 0.0
            features["poly_away_champ"] = 0.0
            features["poly_champ_diff"] = 0.0
            features["poly_home_win_implied"] = 0.36
            features["poly_away_win_implied"] = 0.36

        # 시장 배당 피처 (가장 강한 단일 신호)
        features.update(self.odds_to_features(
            (odds or {}).get("odds_home"),
            (odds or {}).get("odds_draw"),
            (odds or {}).get("odds_away"),
        ))

        features["gd_diff"] = features.get("home_form_gd", 0) - features.get("away_form_gd", 0)
        features["pts_diff"] = features.get("home_form_pts", 0) - features.get("away_form_pts", 0)
        features["attack_diff"] = features.get("home_attack_str", 1) - features.get("away_attack_str", 1)
        features["defense_diff"] = features.get("away_defense_str", 1) - features.get("home_defense_str", 1)
        features["rest_diff"] = features.get("home_rest_days", 7) - features.get("away_rest_days", 7)
        features["pos_diff"] = features.get("away_season_pos", 10) - features.get("home_season_pos", 10)
        return features

    def build_training_dataset(self, matches: pd.DataFrame, poly_odds: dict | None = None) -> pd.DataFrame:
        """전체 경기 데이터에서 학습용 피처 테이블 생성"""
        elo = EloRating(home_advantage=0.0 if self.is_neutral else 100.0)
        elo_history = elo.build_history(matches)

        records = []
        matches_sorted = matches.sort_values("date").reset_index(drop=True)

        # 경기 표에 배당 컬럼이 붙어 있으면 각 행의 배당을 피처로 넘긴다.
        has_odds = {"odds_home", "odds_draw", "odds_away"}.issubset(matches_sorted.columns)

        for idx, row in matches_sorted.iterrows():
            if idx < 20:
                continue
            try:
                row_odds = None
                if has_odds:
                    row_odds = {
                        "odds_home": row.get("odds_home"),
                        "odds_draw": row.get("odds_draw"),
                        "odds_away": row.get("odds_away"),
                    }
                feat = self.build_match_features(
                    matches_sorted, row["home_team"], row["away_team"], row["date"],
                    elo_history=elo_history, poly_odds=poly_odds, odds=row_odds,
                )
                feat["match_id"] = row.get("match_id", idx)
                feat["date"] = row["date"]
                feat["home_team"] = row["home_team"]
                feat["away_team"] = row["away_team"]
                feat["result"] = row["result"]
                records.append(feat)
            except Exception:
                continue

        return pd.DataFrame(records)
