#!/bin/bash
# 토토예측기 자동 실행 스크립트 (crontab용)
# PYTHON 경로를 본인 환경에 맞게 수정하세요 (예: .venv/bin/python3)
PYTHON="${PYTHON:-python3}"
WORKDIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="$WORKDIR/output"

mkdir -p "$LOG_DIR"
DATE=$(date +%Y%m%d)

cd "$WORKDIR" || exit 1

for LEAGUE in 월드컵 EPL 챔피언스리그; do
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
