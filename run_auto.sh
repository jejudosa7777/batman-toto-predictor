#!/bin/bash
# 토토예측기 자동 실행 스크립트 (crontab용)
WORKDIR="$(cd "$(dirname "$0")" && pwd)"
# 프로젝트 전용 가상환경을 기본으로 사용한다. 필요하면 PYTHON=/path/to/python 으로 덮어쓴다.
PYTHON="${PYTHON:-$WORKDIR/.venv/bin/python}"
LOG_DIR="$WORKDIR/output"
# 월드컵이 끝나 프리미어리그·챔피언스리그로 전환(2026-09-01).
# 다른 리그를 돌리려면 LEAGUES="EPL 라리가" 처럼 넘긴다.
LEAGUES="${LEAGUES:-EPL 챔피언스리그}"

mkdir -p "$LOG_DIR"
DATE=$(date +%Y%m%d)

cd "$WORKDIR" || exit 1

for LEAGUE in $LEAGUES; do
    LOG="$LOG_DIR/auto_log_${LEAGUE}_${DATE}.txt"
    echo "===== [$(date '+%Y-%m-%d %H:%M:%S')] $LEAGUE AUTO 시작 =====" >> "$LOG"
    "$PYTHON" -u app.py --mode auto --league "$LEAGUE" >> "$LOG" 2>&1
    EXIT_CODE=$?
    if [ $EXIT_CODE -ne 0 ]; then
        echo "===== [$(date '+%Y-%m-%d %H:%M:%S')] $LEAGUE 오류 (exit $EXIT_CODE) =====" >> "$LOG"
    else
        echo "===== [$(date '+%Y-%m-%d %H:%M:%S')] $LEAGUE AUTO 완료 =====" >> "$LOG"
    fi
done
