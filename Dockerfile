FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

WORKDIR /app

# Устанавливаем системные зависимости
RUN apt-get update
RUN apt-get install -y \
    python3.11 \
    python3-pip \
    python3.11-venv \
    curl \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Создаем виртуальное окружение
RUN python3.11 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Копируем зависимости
COPY requirements.txt .

# Устанавливаем PyTorch с правильным индексом
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu128 && \
    pip install --no-cache-dir -r requirements.txt

# Устанавливаем дополнительно совместимые версии
RUN pip install --no-cache-dir \
    protobuf==3.20.3 \
    onnxruntime-gpu==1.16.3

# Копируем код приложения
COPY ./app /app/app

# Создаем необходимые директории
RUN mkdir -p /app/data /app/models /app/rag_db

# Создаем пользователя для безопасности
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 3000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "3001"]