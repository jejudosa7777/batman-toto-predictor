"""
팀명 표기 통일 — 베트맨 한글 / football-data.org 영문 정식명 / football-data.co.uk 축약 영문

세 곳의 표기가 전부 다르다:
  베트맨            "애스턴 빌라"
  football-data.org "Aston Villa FC"     (학습 데이터 기준 표기)
  football-data.co.uk "Aston Villa"      (과거 배당 CSV)
표기가 매체마다 흔들리므로(아스널/아스날, 울버햄튼/울브스) 별칭을 여러 개 등록하고,
비교 전에 공백·가운뎃점·FC 접미사를 떨어내 정규화한다.
"""
import re

# 영문 정식명(football-data.org 표기) → 별칭들(한글 + 배당 CSV의 축약 영문)
EPL_TEAMS = {
    "AFC Bournemouth": ["본머스", "AFC 본머스", "본머쓰", "Bournemouth"],
    "Arsenal FC": ["아스널", "아스날", "Arsenal"],
    "Aston Villa FC": ["애스턴 빌라", "아스톤 빌라", "아스턴 빌라", "Aston Villa"],
    "Brentford FC": ["브렌트퍼드", "브렌트포드", "Brentford"],
    "Brighton & Hove Albion FC": ["브라이턴", "브라이튼", "브라이턴 앤 호브 알비온",
                                  "브라이튼 호브 알비온", "Brighton"],
    "Burnley FC": ["번리", "Burnley"],
    "Chelsea FC": ["첼시", "Chelsea"],
    "Crystal Palace FC": ["크리스탈 팰리스", "크리스털 팰리스", "크리스탈 팰라스", "Crystal Palace"],
    "Everton FC": ["에버턴", "에버튼", "Everton"],
    "Fulham FC": ["풀럼", "풀햄", "Fulham"],
    "Leeds United FC": ["리즈 유나이티드", "리즈", "Leeds"],
    "Liverpool FC": ["리버풀", "Liverpool"],
    "Manchester City FC": ["맨체스터 시티", "맨시티", "Man City"],
    "Manchester United FC": ["맨체스터 유나이티드", "맨유", "맨체스터 Utd", "Man United"],
    "Newcastle United FC": ["뉴캐슬 유나이티드", "뉴캐슬", "Newcastle"],
    "Nottingham Forest FC": ["노팅엄 포레스트", "노팅엄", "노팅검 포레스트", "Nott'm Forest"],
    "Sunderland AFC": ["선덜랜드", "선더랜드", "Sunderland"],
    "Tottenham Hotspur FC": ["토트넘 홋스퍼", "토트넘", "토트넘 홋스퍼 FC", "Tottenham"],
    "West Ham United FC": ["웨스트햄 유나이티드", "웨스트햄", "웨스트 햄", "West Ham"],
    "Wolverhampton Wanderers FC": ["울버햄튼 원더러스", "울버햄튼", "울브스", "울버햄프턴", "Wolves"],
    # 2026-27 승격팀. 직전 시즌 EPL 기록이 없어 예측 신뢰도가 낮다.
    "Hull City AFC": ["헐 시티", "헐시티", "헐", "Hull"],
    "Coventry City FC": ["코번트리 시티", "코벤트리", "코번트리", "Coventry"],
    "Ipswich Town FC": ["입스위치 타운", "입스위치", "Ipswich"],
    # 승강으로 오르내리는 팀들(회차에 따라 챔피언십으로 잡히기도 한다)
    "Leicester City FC": ["레스터 시티", "레스터", "Leicester"],
    "Southampton FC": ["사우샘프턴", "사우스햄튼", "사우샘튼", "Southampton"],
    "Sheffield United FC": ["셰필드 유나이티드", "셰필드 Utd", "Sheffield United"],
    "Middlesbrough FC": ["미들즈브러", "미들스브로", "Middlesbrough"],
}

# 챔피언스리그에서 자주 나오는 유럽 클럽
UCL_TEAMS = {
    "Real Madrid CF": ["레알 마드리드", "레알마드리드"],
    "FC Barcelona": ["바르셀로나", "FC 바르셀로나"],
    "Club Atlético de Madrid": ["아틀레티코 마드리드", "AT 마드리드", "아틀레티코"],
    "FC Bayern München": ["바이에른 뮌헨", "바이언 뮌헨", "뮌헨"],
    "Borussia Dortmund": ["도르트문트", "보루시아 도르트문트"],
    "Bayer 04 Leverkusen": ["레버쿠젠", "바이엘 레버쿠젠"],
    "RB Leipzig": ["라이프치히", "RB 라이프치히"],
    "Paris Saint-Germain FC": ["파리 생제르맹", "PSG", "파리생제르맹"],
    "Juventus FC": ["유벤투스"],
    "FC Internazionale Milano": ["인테르", "인터 밀란", "인터밀란"],
    "AC Milan": ["AC 밀란", "밀란"],
    "SSC Napoli": ["나폴리"],
    "AS Roma": ["AS 로마", "로마"],
    "Atalanta BC": ["아탈란타"],
    "FC Porto": ["포르투", "FC 포르투"],
    "SL Benfica": ["벤피카"],
    "Sporting Clube de Portugal": ["스포르팅", "스포르팅 CP", "스포르팅 리스본"],
    "AFC Ajax": ["아약스"],
    "PSV": ["PSV", "PSV 에인트호번", "에인트호번"],
    "Feyenoord Rotterdam": ["페예노르트"],
    "Celtic FC": ["셀틱"],
    "Galatasaray SK": ["갈라타사라이"],
    "Club Brugge KV": ["클럽 브뤼헤", "브뤼헤"],
    "FC Red Bull Salzburg": ["잘츠부르크", "레드불 잘츠부르크"],
    "Shakhtar Donetsk": ["샤흐타르 도네츠크", "샤흐타르"],
    "FC Copenhagen": ["코펜하겐"],
    "BSC Young Boys": ["영 보이즈"],
    "Sparta Praha": ["스파르타 프라하"],
    "GNK Dinamo Zagreb": ["디나모 자그레브"],
    "VfB Stuttgart": ["슈투트가르트"],
    "LOSC Lille": ["릴", "LOSC 릴"],
    "AS Monaco FC": ["모나코", "AS 모나코"],
    "Stade Brestois 29": ["브레스트"],
    "Girona FC": ["지로나"],
    "Athletic Club": ["아틀레틱 빌바오", "빌바오"],
    "Villarreal CF": ["비야레알"],
    "Sevilla FC": ["세비야"],
    "Olympique de Marseille": ["마르세유"],
}


def normalize(name: str) -> str:
    """비교용 정규화: 공백·가운뎃점·괄호·클럽 접미사 제거 후 소문자화"""
    if not name:
        return ""
    s = str(name).strip()
    s = re.sub(r"\(.*?\)", "", s)                      # 괄호 주석 제거
    s = re.sub(r"[·・\-_/]", "", s)                     # 구분 기호 제거
    s = re.sub(r"\b(FC|AFC|CF|SC|AC|SSC|SL|KV|SK|BC|CD)\b", "", s, flags=re.I)
    s = re.sub(r"\s+", "", s)                           # 모든 공백 제거
    return s.lower()


def _build_lookup() -> dict:
    """정규화된 별칭 → 영문 정식명"""
    table = {}
    for group in (EPL_TEAMS, UCL_TEAMS):
        for eng, aliases in group.items():
            table[normalize(eng)] = eng
            for a in aliases:
                table[normalize(a)] = eng
    return table


_LOOKUP = _build_lookup()


def to_english(korean_name: str, known_teams: list[str] = None) -> str | None:
    """
    베트맨 한글 팀명 → 영문 정식명.
    known_teams(학습 데이터에 실제로 있는 팀 목록)를 주면 그 안에서 한 번 더 대조해
    표기 차이(예: 'Tottenham Hotspur FC' vs 'Tottenham Hotspur')를 흡수한다.
    매칭 실패 시 None.
    """
    key = normalize(korean_name)
    if not key:
        return None

    eng = _LOOKUP.get(key)

    if eng is None:
        # 부분 일치 시도: 베트맨이 '토트넘 홋스퍼 FC'처럼 길게 줄 때
        for alias_key, alias_eng in _LOOKUP.items():
            if alias_key and (alias_key in key or key in alias_key):
                eng = alias_eng
                break

    if eng is None:
        return None

    if known_teams:
        norm_known = {normalize(t): t for t in known_teams}
        # 정식명이 학습 데이터에 그대로 있으면 그 표기를 쓴다
        if normalize(eng) in norm_known:
            return norm_known[normalize(eng)]
        # 없으면 부분 일치로 한 번 더
        for nk, orig in norm_known.items():
            if nk and (nk in normalize(eng) or normalize(eng) in nk):
                return orig
        return None  # 학습 데이터에 없는 팀(승격팀 등)

    return eng


def map_teams(home_ko: str, away_ko: str, known_teams: list[str] = None):
    """(home_eng, away_eng) 반환. 하나라도 실패하면 그 자리에 None."""
    return to_english(home_ko, known_teams), to_english(away_ko, known_teams)
