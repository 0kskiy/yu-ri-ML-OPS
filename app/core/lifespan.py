import asyncio
from contextlib import asynccontextmanager
import logging
from typing import Dict, Any

from config import settings
from services.rag_service import RAGService
from services.llm_service import LLMService
from services.rerank_service import RerankService
from dependencies import get_services, set_llm_service, set_rag_service, set_rerank_service

logger = logging.getLogger(__name__)

class LifespanManager:
    def __init__(self):
        self.services: Dict[str, Any] = {}
        self._initialized = False
    
    async def startup(self):
        """Инициализация сервисов"""
        if self._initialized:
            return
        
        logger.info("Starting service initialization...")
        
        try:
             # Инициализируем Reranker сервис
            self.services["reranker"] = RerankService(
                model_path=settings.reranker_model_path,
                device=settings.reranker_device,
            )
            await self.services["reranker"].initialize()
            
            # Инициализируем RAG сервис
            self.services["rag"] = RAGService(
                model_path=settings.rag_model_path,
                db_path=settings.db_path,
                examples_jsonl=settings.examples_jsonl,
                laws_jsonl=settings.laws_jsonl,
                device=settings.embed_device
            )
            await self.services["rag"].initialize()
            
            # Инициализируем LLM сервис
            self.services["llm"] = LLMService(
                api_key=settings.deepseek_api_key,
                timeout=settings.request_timeout
            )
            await self.services["llm"].initialize()
        
            # Устанавливаем глобальные переменные
            set_rerank_service(self.services["reranker"])
            set_rag_service(self.services["rag"])
            set_llm_service(self.services["llm"])
            
            self._initialized = True
            logger.info("✓ All services initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize services: {e}")
            await self.shutdown()
            raise
    
    async def shutdown(self):
        """Остановка сервисов"""
        logger.info("Shutting down services...")
        
        for name, service in self.services.items():
            try:
                if hasattr(service, 'close'):
                    await service.close()
                elif hasattr(service, 'shutdown'):
                    await service.shutdown()
                logger.info(f"✓ Service {name} shut down")
            except Exception as e:
                logger.error(f"Error shutting down {name}: {e}")
        
        self.services.clear()
        self._initialized = False
        logger.info("All services shut down")

@asynccontextmanager
async def lifespan_manager(app):
    """Контекстный менеджер для управления жизненным циклом"""
    manager = LifespanManager()
    
    try:
        await manager.startup()
        app.state.services = manager.services
        yield
    finally:
        await manager.shutdown()