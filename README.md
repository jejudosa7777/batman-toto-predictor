# ⚽ 배트맨토토 예측기

베트맨 프로토 승부식 경기의 결과를 머신러닝으로 예측하는 프로젝트입니다.  
축구 경기 데이터, 배당 흐름, 부상 정보, 팀 징크스를 종합해 승/무/패 확률을 산출합니다.

> ⚠️ **면책 조항**: 이 프로젝트는 학습 및 연구 목적입니다. 스포츠 결과 예측은 불확실하며, 수익을 보장하지 않습니다. 도박은 본인 책임 하에 신중하게 하세요.

---

## 🔑 필요한 API 키 (모두 무료)

| API | 용도 | 발급처 |
|---|---|---|
| `FOOTBALL_DATA_API_KEY` | 리그 경기 결과·순위 수집 | [football-data.org](https://www.football-data.org) |
| `API_FOOTBALL_KEY` | 선수/팀 통계 | [RapidAPI - api-sports](https://rapidapi.com/api-sports/api/api-football) |
| `RAPIDAPI_KEY` | 실시간 스코어 | [RapidAPI - free-api-live-football-data](https://rapidapi.com) |

---

## ⚡ 빠른 시작

### 1. 설치

```bash
git clone https://github.com/jejudosa7777/batman-toto-predictor.git
cd batman-toto-predictor
pip install -r requirements.txt
playwright install chromium
```

### 2. API 키 설정

```bash
cp .env.example .env
# .env 파일을 열어 API 키 입력
```

### 3. 예측 실행

```bash
# 특정 리그 추천
python app.py --mode recommend --league EPL

# 베트맨 프로토 직접 스크래핑 후 예측
python betman_predict.py

# 매일 자동 예측 (출력 파일 저장)
python daily_predict.py
```

### 4. 모델 학습

```bash
# 특정 리그 전체 학습
python app.py --mode train --league EPL

# 증분 학습 (새 경기 결과 반영)
python daily_train.py
```

---

## 🧠 예측 모델 구조

```
경기 데이터 수집 (football-data.org / RapidAPI)
        ↓
특성 엔지니어링 (최근 5경기 폼, 홈/원정 기록, 골 득실, 부상자)
        ↓
징크스 인코딩 (특정 상대 전적, 스타디움 징크스)
        ↓
앙상블 예측 (XGBoost + LightGBM) + Transformer 예측 + 시장확률(Polymarket)
        ↓
스태킹 블렌더 (로지스틱 회귀) — 결합 가중치를 확정 결과 이력에서 직접 학습
        ↓
베트맨 배당 교차 검증 → 최종 추천
```

### 스태킹 블렌더 (`analysis/blender.py`)

앙상블·Transformer·시장확률을 합칠 때 쓰던 고정 가중치(예: 0.5/0.3/0.2)를
로지스틱 회귀 스태킹으로 대체했다. 매일 `daily_train.py`가 확정 경기 결과를
`models/saved/prediction_log.csv`에 쌓고, 라벨이 일정량(기본 20건) 이상 모이면
자동으로 재학습해 결합 가중치와 무승부 보정을 갱신한다. 데이터가 부족한
초기에는 기존과 동일한 고정 가중치로 안전하게 폴백한다.

### 워크포워드 백테스트 (`backtest.py`)

랜덤 분할 검증 정확도는 시계열 데이터에서 낙관적으로 부풀 수 있다.
`backtest.py`는 과거 경기를 시간순으로 재생하며 매 경기마다 "그 시점까지의
데이터만" 사용해 학습·예측해 실제 운영과 동일한 조건에서 적중률을 측정한다.

```bash
python backtest.py --league 월드컵 --retrain-every 10 --warmup 40
```

### 핵심 특성

| 카테고리 | 특성 예시 |
|---|---|
| 폼 | 최근 5경기 승점, 득점 평균, 실점 평균 |
| 홈/원정 | 홈 승률, 원정 승률, 홈 이점 계수 |
| 부상 | 핵심 선수 출전 여부, 부상자 명단 |
| 배당 | 오픈 배당 vs 현재 배당 변동폭 |
| 징크스 | 상대 전적 승률, 특정 요일/경기장 성적 |

---

## 📁 프로젝트 구조

```
batman-toto-predictor/
├── app.py                  # 메인 진입점 (학습/추천/자동 모드)
├── betman_predict.py       # 베트맨 프로토 스크래핑 + 예측
├── daily_predict.py        # 매일 자동 예측 (헤르메스 크론용)
├── daily_train.py          # 매일 증분 학습
├── backtest.py             # 워크포워드 백테스트 (진짜 적중률 측정)
├── run_auto.sh             # 크론탭 자동화 셸 스크립트
│
├── scrapers/
│   ├── football_data.py    # football-data.org API 래퍼
│   ├── rapidapi_football.py# RapidAPI 래퍼 (실시간 데이터)
│   ├── betman_scraper.py   # 베트맨 프로토 웹 스크래퍼 (Playwright)
│   ├── odds_scraper.py     # 배당 데이터 수집
│   ├── news_scraper.py     # 부상/뉴스 크롤링
│   ├── injury_tracker.py   # 부상자 명단 추적
│   └── polymarket.py       # Polymarket 예측 시장 데이터
│
├── analysis/
│   ├── feature_engineering.py  # 특성 생성 파이프라인
│   ├── jinx_encoder.py         # 팀 징크스 인코딩
│   ├── sentiment.py            # 뉴스 감성 분석
│   └── blender.py              # 앙상블/Transformer/시장확률 스태킹 블렌더
│
├── models/
│   ├── predictor.py            # XGBoost+LightGBM 앙상블 예측기
│   ├── transformer_predictor.py# Transformer 기반 예측기
│   └── saved/                  # 학습된 모델 + 블렌더 이력 로그 (gitignore)
│
├── football_jinx_features_ko.json  # 징크스 특성 정의 (한국어)
├── .env.example            # API 키 설정 예시
└── requirements.txt
```

---

## 🛠️ 크론탭 자동화 예시

```bash
# 매일 16:00 증분 학습
0 16 * * * PYTHON=/path/to/venv/bin/python3 bash /path/to/run_auto.sh

# 매일 11:30 예측 실행 (헤르메스 크론 연동)
30 11 * * * python /path/to/daily_predict.py
```

---

## 🌐 지원 리그

`EPL`, `라리가`, `분데스리가`, `세리에A`, `리그앙`, `챔피언스리그`, `월드컵`, `K리그`
