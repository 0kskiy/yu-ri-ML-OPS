import asyncio
from typing import List, Dict, Any, Tuple
import logging
from functools import lru_cache
import hashlib

from rag.vector_store import RAGVectorStore
from rag.embedder import EmbeddingModel
from rag.loader import DataLoader
from rag.prompt_templates import PromptTemplates

logger = logging.getLogger(__name__)

class RAGService:
    def __init__(
        self,
        model_path: str,
        db_path: str,
        examples_jsonl: str,
        laws_jsonl: str,
        device: str = "cuda"
    ):
        self.model_path = model_path
        self.db_path = db_path
        self.examples_jsonl = examples_jsonl
        self.laws_jsonl = laws_jsonl
        self.device = device
        
        self.embedder = None
        self.examples_store = None
        self.laws_store = None
        self.prompt_templates = PromptTemplates()
    
    async def initialize(self):
        """Асинхронная инициализация"""
        logger.info("Initializing RAG service...")
        
        # Загружаем модель эмбеддингов
        self.embedder = EmbeddingModel(
            model_path=self.model_path,
            device=self.device,
        )
        await self.embedder.load()
        
        # Создаем векторные хранилища
        self.examples_store = RAGVectorStore(
            embedder=self.embedder,
            db_path=self.db_path,
            collection_name="examples"
        )
        
        self.laws_store = RAGVectorStore(
            embedder=self.embedder,
            db_path=self.db_path,
            collection_name="laws"
        )
        
        # Загружаем данные если коллекции пусты
        await self._load_data_if_needed()
        
        logger.info("✓ RAG service initialized")
    
    async def _load_data_if_needed(self):
        """Загружает данные если коллекции пусты"""
        tasks = []
        
        if self.examples_store.is_empty():
            tasks.append(self._load_examples())
        
        if self.laws_store.is_empty():
            tasks.append(self._load_laws())
        
        if tasks:
            await asyncio.gather(*tasks)
    
    async def _load_examples(self):
        """Загружает примеры"""
        loader = DataLoader(self.examples_jsonl, collection_type="examples")
        docs, metas, ids = loader.load()
        self.examples_store.add_documents(docs, metas, ids)
        logger.info(f"Loaded {len(docs)} examples")
    
    async def _load_laws(self):
        """Загружает законы"""
        loader = DataLoader(self.laws_jsonl, collection_type="laws")
        docs, metas, ids = loader.load()
        self.laws_store.add_documents(docs, metas, ids)
        logger.info(f"Loaded {len(docs)} laws")
    
    @lru_cache(maxsize=100)
    def _cached_search(self, query: str, collection: str, n: int):
        """Кэшированный поиск"""
        if collection == "examples":
            return self.examples_store.search(query, n)
        else:
            return self.laws_store.search(query, n)
    
    async def search(self, query: str, n_examples: int = 2, n_laws: int = 3):
        """Параллельный поиск в обеих коллекциях"""
        # Выполняем поиск в пуле потоков (т.к. ChromaDB синхронная)
        loop = asyncio.get_event_loop()
        
        examples_task = loop.run_in_executor(
            None,
            self._cached_search,
            query, "examples", n_examples
        )
        
        laws_task = loop.run_in_executor(
            None,
            self._cached_search,
            query, "laws", n_laws
        )
        
        examples, laws = await asyncio.gather(examples_task, laws_task)
        return examples, laws
    
    def format_context(self, examples: List[Dict], laws: List[Dict], return_raw=False) -> str | Tuple[List[str], Dict]:
        """Форматирует контекст для промпта"""
        return self.prompt_templates.format_context(
            examples=examples,
            laws=laws,
            return_raw=return_raw
        )
    
    async def close(self):
        """Очистка ресурсов"""
        if self.embedder:
            await self.embedder.unload()