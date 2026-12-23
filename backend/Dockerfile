# Tools only: the code is mounted at run time, so edits need no rebuild.
FROM python:3.11-slim
RUN pip install --no-cache-dir "numpy>=2" "pytest>=8" "ruff>=0.6" "httpx>=0.27" "fastapi>=0.115" "uvicorn[standard]>=0.30" \
 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
ENV PYTHONPATH=/work/backend PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /work/backend
