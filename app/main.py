from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from contextlib import asynccontextmanager
import logging

from config import settings
from core.lifespan import lifespan_manager
from core.monitoring import setup_metrics
from routes.api import router as api_router
from utils.logging import setup_logging

# Настраиваем логирование
setup_logging(level=settings.log_level)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def app_lifespan(app: FastAPI):
    """Жизненный цикл приложения"""
    async with lifespan_manager(app):
        yield

# Создаем приложение
app = FastAPI(
    title="Legal RAG Service",
    description="Сервис юридического анализа договоров с RAG",
    version="1.0.0",
    lifespan=app_lifespan
)

# Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)

# Мониторинг
setup_metrics(app)

# Роуты
app.include_router(api_router, prefix="/api/v1")

@app.get("/")
async def root():
    return {
        "service": "Legal RAG API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }