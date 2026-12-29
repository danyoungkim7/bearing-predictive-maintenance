# 베어링 예지보전 서비스 이미지 (FastAPI 추론 서버와 Streamlit 대시보드가 같은 이미지를 씀)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY legacy/rul_system/requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# 코드만 이미지에 넣고, 데이터(data/)와 모델(checkpoints/)은 compose에서 읽기 전용으로 연결
COPY src/ src/
COPY legacy/ legacy/

EXPOSE 8000 8501
