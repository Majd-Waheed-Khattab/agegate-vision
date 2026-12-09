FROM python:3.11-slim

WORKDIR /app

# مكتبات النظام اللازمة لـ OpenCV و InsightFace و git
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# تثبيت PyTorch نسخة CPU لتقليل حجم الحاوية
RUN pip install --no-cache-dir "setuptools<70" && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]