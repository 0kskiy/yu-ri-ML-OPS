import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging
from typing import List, Tuple, Optional
import asyncio
from concurrent.futures import ThreadPoolExecutor
import numpy as np

logger = logging.getLogger(__name__)

class RerankService:
    def __init__(
        self,
        model_path: str = "Qwen/Qwen3-Reranker-0.6B",
        device: str = "cpu",
        max_length: int = 8192,
    ):
        self.model_path = model_path
        self.device = device
        self.max_length = max_length
        self.model = None
        self.tokenizer = None
        self.prefix_tokens = None
        self.suffix_tokens = None
        self.token_false_id = None
        self.token_true_id = None
        
    async def initialize(self):
        """Асинхронная инициализация модели reranker"""
        logger.info(f"Initializing Rerank service from {self.model_path}...")
        
        self._load_model()
            
        logger.info("✓ Rerank service initialized successfully")
    
    def _load_model(self):
        """Синхронная загрузка модели"""
        # Настройка загрузки модели
        model_kwargs = {
            "torch_dtype": torch.float16,
            "device_map": self.device,
        }
        
        
        # Загрузка модели и токенизатора
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            **model_kwargs
        ).eval()
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            padding_side='left'
        )
        
        # Инициализация специальных токенов
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        
        # Подготовка префикса и суффикса
        prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        
        self.prefix_tokens = self.tokenizer.encode(
            prefix,
            add_special_tokens=False
        )
        self.suffix_tokens = self.tokenizer.encode(
            suffix,
            add_special_tokens=False
        )
    
    def _format_instruction(
        self, 
        instruction: str, 
        query: str, 
        document: str
    ) -> str:
        """Форматирование инструкции для модели"""
        if instruction is None:
            instruction = 'Given a web search query, retrieve relevant passages that answer the query'
        
        return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"
    
    def _process_inputs(self, pairs: List[str]) -> dict:
        """Токенизация батча"""
        inputs = self.tokenizer(
            pairs, 
            padding=False, 
            truncation='longest_first',
            return_attention_mask=False, 
            max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        )
        
        for i, ele in enumerate(inputs['input_ids']):
            inputs['input_ids'][i] = self.prefix_tokens + ele + self.suffix_tokens
        
        inputs = self.tokenizer.pad(
            inputs, 
            padding=True, 
            return_tensors="pt", 
            max_length=self.max_length
        )
        
        for key in inputs:
            inputs[key] = inputs[key].to(self.model.device)
        
        return inputs
    
    @torch.no_grad()
    def _compute_logits(self, inputs: dict) -> List[float]:
        """Вычисление скоринга"""
        batch_scores = self.model(**inputs).logits[:, -1, :]
        true_vector = batch_scores[:, self.token_true_id]
        false_vector = batch_scores[:, self.token_false_id]
        batch_scores = torch.stack([false_vector, true_vector], dim=1)
        batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
        scores = batch_scores[:, 1].exp().tolist()
        return scores
    
    async def rerank_batch(
        self,
        query: str,
        documents: List[str],
        instruction: Optional[str] = None,
        batch_size: int = 8
    ) -> List[Tuple[str, float]]:
        """
        Переранжирование документов для запроса
        
        Args:
            query: Запрос
            documents: Список документов для ранжирования
            instruction: Инструкция для модели
            batch_size: Размер батча
            
        Returns:
            Список кортежей (документ, score) отсортированный по score
        """
        if not self.model:
            raise RuntimeError("Rerank service not initialized")
        
        try:
            # Подготовка пар для обработки
            pairs = [
                self._format_instruction(instruction, query, doc)
                for doc in documents
            ]
            
            scores = []
            
            # Обработка батчами
            for i in range(0, len(pairs), batch_size):
                batch_pairs = pairs[i:i + batch_size]
                
                # Токенизация и вычисление в отдельном потоке
                batch_scores = self._score_batch(batch_pairs)
                
                scores.extend(batch_scores)
            
            # Сортировка документов по score (убывание)
            sorted_docs = sorted(
                zip(documents, scores),
                key=lambda x: x[1],
                reverse=True
            )
            
            return sorted_docs
            
        except Exception as e:
            logger.error(f"Error in rerank_batch: {e}")
            raise
    
    def _score_batch(self, pairs: List[str]) -> List[float]:
        """Синхронная обработка батча"""
        inputs = self._process_inputs(pairs)
        return self._compute_logits(inputs)
    
    async def filter_by_threshold(
        self,
        query: str,
        documents: List[str],
        threshold: float = 0.5,
        instruction: Optional[str] = None
    ) -> List[Tuple[str, float]]:
        """
        Фильтрация документов по порогу релевантности
        """
        reranked = await self.rerank_batch(query, documents, instruction)
        return [(doc, score) for doc, score in reranked if score >= threshold]
    
    async def close(self):
        """Очистка ресурсов"""
        if self.executor:
            self.executor.shutdown(wait=True)
        
        if self.model:
            del self.model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        logger.info("✓ Rerank service closed")