import torch
from sentence_transformers import SentenceTransformer
from typing import Optional
import logging
import asyncio
import os

logger = logging.getLogger(__name__)

class EmbeddingModel:
    def __init__(
        self,
        model_path: str,
        model_name: str = 'Qwen/Qwen3-Embedding-4B',
        device: str = "cuda",
        dtype: torch.dtype = torch.float32
    ):
        self.model_path = model_path
        self.device = device
        self.model_name = model_name
        self.dtype = dtype
        self.model = None
        
        # Проверяем, существует ли модель локально
        self.local_model = os.path.exists(model_path)
    
    async def load(self):
        """Асинхронная загрузка модели"""
        logger.info(f"Loading embedding model from {self.model_path}...")
        
        try:
            # Загружаем в отдельном потоке чтобы не блокировать event loop
            loop = asyncio.get_event_loop()
            self.model = await loop.run_in_executor(
                None,
                self._load_model_safe
            )
            
            logger.info("✓ Embedding model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            # Пробуем загрузить с помощью fallback метода
            await self._load_fallback()
    
    def _load_model_safe(self) -> SentenceTransformer:
        """Синхронная загрузка модели с обработкой ошибок"""
        try:
            # Вариант 1: Попробовать загрузить локальную модель
            if self.local_model:
                logger.info("Loading model from local path...")
                model = SentenceTransformer(
                    model_name_or_path=self.model_path,
                    device=self.device,
                    trust_remote_code=True
                )
            else:
                # Вариант 2: Загрузить из HuggingFace Hub
                logger.info("Downloading model from HuggingFace Hub...")
                model = SentenceTransformer(
                    model_name_or_path=self.model_name,
                    device=self.device,
                    model_kwargs={
                        'torch_dtype': self.dtype,
                        'trust_remote_code': True
                    }
                )
            
            return model
            
        except ImportError as e:
            if "cached_download" in str(e):
                logger.warning("Detected cached_download import error, using alternative approach...")
                return self._load_model_alternative()
            raise
    
    def _load_model_alternative(self) -> SentenceTransformer:
        """Альтернативный метод загрузки модели"""
        # Импортируем здесь, чтобы избежать проблем с версиями
        from transformers import AutoTokenizer, AutoModel
        import torch.nn.functional as F
        
        logger.info("Using alternative model loading method...")
        
        # Загружаем модель и токенизатор напрямую через transformers
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True
        )
        
        model = AutoModel.from_pretrained(
            self.model_path,
            torch_dtype=self.dtype,
            trust_remote_code=True,
            device_map=self.device
        )
        
        # Создаем обертку для совместимости с SentenceTransformer API
        class ModelWrapper:
            def __init__(self, model, tokenizer):
                self.model = model
                self.tokenizer = tokenizer
                self.max_seq_length = 8192
            
            def encode(self, texts, **kwargs):
                # Простая реализация encode
                inputs = self.tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_length,
                    return_tensors="pt"
                ).to(self.device)
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    embeddings = outputs.last_hidden_state[:, 0, :]
                    embeddings = F.normalize(embeddings, p=2, dim=1)
                
                if kwargs.get('convert_to_tensor', False):
                    return embeddings
                return embeddings.cpu().numpy()
        
        wrapper = ModelWrapper(model, tokenizer)
        wrapper.max_seq_length = 8192
        
        return wrapper
    
    async def _load_fallback(self):
        """Fallback загрузка с использованием более простой модели"""
        logger.warning("Falling back to simpler model...")
        
        try:
            # Используем более легкую модель как fallback
            fallback_model = "sentence-transformers/all-MiniLM-L6-v2"
            
            loop = asyncio.get_event_loop()
            self.model = await loop.run_in_executor(
                None,
                lambda: SentenceTransformer(fallback_model, device=self.device)
            )
            
            logger.info(f"✓ Loaded fallback model: {fallback_model}")
            
        except Exception as e:
            logger.error(f"Failed to load fallback model: {e}")
            raise RuntimeError("Unable to load any embedding model")
    
    def encode(
        self,
        texts: list,
        batch_size: int = 4,
        **kwargs
    ):
        """Кодирование текстов"""
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        # Проверяем, является ли модель оберткой
        if hasattr(self.model, 'encode'):
            # Это стандартный SentenceTransformer
            with torch.inference_mode():
                return self.model.encode(
                    texts,
                    batch_size=batch_size,
                    convert_to_tensor=True,
                    normalize_embeddings=True,
                    **kwargs
                )
        else:
            # Это наша обертка
            return self.model.encode(texts, **kwargs)
    
    async def unload(self):
        """Выгрузка модели из памяти"""
        if self.model:
            del self.model
            self.model = None
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        logger.info("Embedding model unloaded")