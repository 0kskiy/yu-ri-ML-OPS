from typing import Generator, Dict, Any
from fastapi import Depends, HTTPException, status
from contextlib import contextmanager
import logging

from config import settings
from services.rag_service import RAGService
from services.llm_service import LLMService
from services.rerank_service import RerankService
from core.cache import CacheManager
from schemas import ErrorResponse

logger = logging.getLogger(__name__)

# Глобальные переменные для синглтонов
_rag_service: RAGService = None
_llm_service: LLMService = None
_rerank_service: RerankService = None
_cache_manager: CacheManager = None

async def get_settings():
    """Зависимость для получения настроек"""
    return settings

def set_rag_service(service: RAGService):
    """Установить RAG сервис (вызывается из lifespan)"""
    global _rag_service
    _rag_service = service

def set_rerank_service(service: RerankService):
    """Установить RAG сервис (вызывается из lifespan)"""
    global _rerank_service
    _rerank_service = service

def set_llm_service(service: LLMService):
    """Установить LLM сервис (вызывается из lifespan)"""
    global _llm_service
    _llm_service = service

async def get_cache_manager() -> CacheManager:
    """Зависимость для получения менеджера кэша"""
    global _cache_manager
    
    if _cache_manager is None:
        from app.core.cache import CacheManager
        _cache_manager = CacheManager()
        await _cache_manager.initialize()
        logger.info("Cache manager initialized")
    
    return _cache_manager

async def get_rag_service() -> RAGService:
    """Зависимость для получения RAG сервиса"""
    global _rag_service
    
    if _rag_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service is not initialized"
        )
    
    return _rag_service
    
async def get_rerank_service() -> RerankService:
    """Зависимость для получения RAG сервиса"""
    global _rerank_service
    
    if _rerank_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Rerank service is not initialized"
        )
    
    return _rerank_service

async def get_llm_service() -> LLMService:
    """Зависимость для получения LLM сервиса"""
    global _llm_service
    
    if _llm_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM service is not initialized"
        )
    
    return _llm_service

async def get_services() -> Dict[str, Any]:
    """Зависимость для получения всех сервисов"""
    return {
        "rag": await get_rag_service(),
        "llm": await get_llm_service(),
        "cache": await get_cache_manager(),
        "settings": await get_settings()
    }

def set_rag_service(service: RAGService):
    """Установка RAG сервиса (используется в lifespan)"""
    global _rag_service
    _rag_service = service

def set_llm_service(service: LLMService):
    """Установка LLM сервиса (используется в lifespan)"""
    global _llm_service
    _llm_service = service

def set_cache_manager(manager: CacheManager):
    """Установка менеджера кэша (используется в lifespan)"""
    global _cache_manager
    _cache_manager = manager

@contextmanager
def service_context():
    """Контекстный менеджер для временного переопределения сервисов"""
    global _rag_service, _llm_service, _cache_manager
    
    original_rag = _rag_service
    original_llm = _llm_service
    original_cache = _cache_manager
    
    try:
        yield
    finally:
        _rag_service = original_rag
        _llm_service = original_llm
        _cache_manager = original_cache

class RateLimiter:
    """Простой rate limiter"""
    def __init__(self, requests_per_minute: int = 60):
        import time
        from collections import deque
        self.requests_per_minute = requests_per_minute
        self.requests = deque()
    
    async def __call__(self):
        import time
        current_time = time.time()
        
        # Удаляем старые запросы
        while self.requests and self.requests[0] < current_time - 60:
            self.requests.popleft()
        
        # Проверяем лимит
        if len(self.requests) >= self.requests_per_minute:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded. Maximum {self.requests_per_minute} requests per minute."
            )
        
        # Добавляем текущий запрос
        self.requests.append(current_time)

# Создаем инстанс rate limiter с настройками из конфига
rate_limiter = RateLimiter(requests_per_minute=60)

async def get_rate_limiter():
    """Зависимость для rate limiting"""
    return rate_limiter

class RequestIDMiddleware:
    """Middleware для добавления ID запроса"""
    def __init__(self):
        import uuid

    async def __call__(self, request_id: str = None):
        import uuid
        if request_id is None:
            request_id = str(uuid.uuid4())
        return request_id

async def get_request_id() -> str:
    """Зависимость для получения ID запроса"""
    import uuid
    return str(uuid.uuid4())

async def validate_api_key(api_key: str = None) -> bool:
    """Валидация API ключа (опционально)"""
    # В будущем можно добавить проверку API ключей
    if settings.deepseek_api_key:
        # Базовая проверка (можно расширить)
        return True
    return True

async def api_key_security(api_key: str = None):
    """Security dependency для API ключей"""
    if not await validate_api_key(api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key"
        )
    return api_key

class ServiceHealthChecker:
    """Проверка здоровья сервисов"""
    
    @staticmethod
    async def check_rag_health(rag_service: RAGService) -> bool:
        """Проверка здоровья RAG сервиса"""
        try:
            if rag_service is None:
                return False
            # Проверяем, что коллекции доступны
            examples_count = rag_service.examples_store.count() if rag_service.examples_store else 0
            laws_count = rag_service.laws_store.count() if rag_service.laws_store else 0
            return examples_count > 0 and laws_count > 0
        except Exception as e:
            logger.error(f"RAG health check failed: {e}")
            return False
    
    @staticmethod
    async def check_llm_health(llm_service: LLMService) -> bool:
        """Проверка здоровья LLM сервиса"""
        try:
            if llm_service is None or llm_service.session is None:
                return False
            # Простая проверка подключения
            return llm_service.session is not None
        except Exception as e:
            logger.error(f"LLM health check failed: {e}")
            return False

async def get_health_checker() -> ServiceHealthChecker:
    """Зависимость для проверки здоровья"""
    return ServiceHealthChecker()