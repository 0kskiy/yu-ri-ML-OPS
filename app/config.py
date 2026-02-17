from pydantic_settings import BaseSettings
from typing import Optional
import os

class Settings(BaseSettings):
    # API ключи
    deepseek_api_key: str = 'sk-7f37677dea774360a5454bccfc7ce838'
    
    # Пути
    db_path: str = r"./rag_db"
    rag_model_path: str = "../models/qwen-embedding"
    reranker_model_path: str = "Qwen/Qwen3-Reranker-0.6B"
    examples_jsonl: str = "./data/examples.jsonl"
    laws_jsonl: str = "./data/laws.jsonl"
    
    # Параметры модели RAG
    embed_device: str = "cuda"
    embed_batch_size: int = 4
    embed_max_length: int = 8192

    # Параметры модели Reranker
    reranker_device: str = "cpu"
    
    # Параметры API
    default_max_tokens: int = 800
    default_temperature: float = 0.3
    max_prompt_length: int = 10000
    
    # Настройки производительности
    search_top_k: int = 3
    cache_ttl: int = 3600
    request_timeout: int = 300
    
    # Логирование
    log_level: str = "INFO"
    
    class Config:
        env_file = ".env"
        case_sensitive = False

settings = Settings()