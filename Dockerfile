# 정비 판단 시스템 (판단 서버와 화면이 같은 이미지를 쓴다)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# 코드와 고정한 규칙, 검증 결과만 넣고 진동 데이터(data/)는 compose에서 읽기 전용으로 연결한다
COPY src/ src/
COPY results/23_maintenance_decision/exp06_frozen_rules.json results/23_maintenance_decision/
COPY results/24_decision_system/ results/24_decision_system/
COPY dashboard.py .
COPY .streamlit/ .streamlit/

EXPOSE 8000 8501
