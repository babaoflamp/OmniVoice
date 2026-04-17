#!/bin/bash
# OmniVoice 정지 스크립트

echo "실행 중인 OmniVoice 프로세스를 찾는 중..."

# 1. omnivoice/cli/demo.py를 실행 중인 프로세스 ID(PID) 찾기
PIDS=$(pgrep -f "omnivoice/cli/demo.py")

if [ -z "$PIDS" ]; then
    echo "현재 실행 중인 OmniVoice 프로세스가 없습니다."
else
    echo "OmniVoice 프로세스(PIDs: $PIDS)를 종료합니다..."
    kill $PIDS
    # 프로세스가 완전히 종료될 때까지 잠시 대기
    sleep 1
    
    # 여전히 남아있는지 확인
    STILL_RUNNING=$(pgrep -f "omnivoice/cli/demo.py")
    if [ -z "$STILL_RUNNING" ]; then
        echo "성공적으로 종료되었습니다."
    else
        echo "강제 종료를 시도합니다..."
        kill -9 $STILL_RUNNING
        echo "강제 종료되었습니다."
    fi
fi
