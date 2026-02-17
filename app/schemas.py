from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any
from datetime import datetime
import re

class GenRequestRAG(BaseModel):
    """Запрос на генерацию RAG обогащения промпта"""
    prompt: str = Field(..., description="Текст для подбора RAG", min_length=10, max_length=8192),

class GenResponseRAG(BaseModel):
    """Ответ на RAG запрос"""
    examples: List[dict] = Field(..., description="Аналогичные вопросы"),
    laws: List[str] = Field(..., description="Подобранные чанки законов"),
    processing_time: Optional[float] = Field(None, description="Время обработки в секундах")
    
    class Config:
        json_schema_extra = {
            "example": {
                "examples": [{'instruction': 'Проанализируй следующий текст...', 
                              'input': 'Пункт 7. Стороны могут использовать...',
                             'output': 'Уязвимость: Полное отсутствие режима конфиденциальности...'}, {'instruction': '...', 'input': '...', 'output': '...'}],
                "examples": ["ФЗ ..., глава 5, пункт 3: ...", "..."],
                "processing_time": 2.5,
            }
        }

class RerankItem(BaseModel):
    """Элемент переранжированного результата"""
    document: str
    score: float = Field(ge=0.0, le=1.0)
    rank: int = Field(ge=1)

class RerankResponse(BaseModel):
    """Ответ с переранжированными документами"""
    query: str
    items: List[RerankItem]
    count: int

class RerankRequest(BaseModel):
    """Запрос на переранжирование"""
    query: str
    documents: List[str]
    instruction: Optional[str] = None
    threshold: Optional[float] = Field(default=0, ge=0.0, le=1.0)
    batch_size: Optional[int] = Field(default=8, ge=1, le=32)

    
class GenResponseRerank(BaseModel):
    """Ответ на RAG запрос"""
    examples: List[dict] = Field(..., description="Аналогичные вопросы"),
    laws: List[str] = Field(..., description="Подобранные чанки законов"),
    processing_time: Optional[float] = Field(None, description="Время обработки в секундах")
    
    class Config:
        json_schema_extra = {
            "example": {
                "examples": [{'instruction': 'Проанализируй следующий текст...', 
                              'input': 'Пункт 7. Стороны могут использовать...',
                             'output': 'Уязвимость: Полное отсутствие режима конфиденциальности...'}, {'instruction': '...', 'input': '...', 'output': '...'}],
                "examples": ["ФЗ ..., глава 5, пункт 3: ...", "..."],
                "processing_time": 2.5,
            }
        }


class GenRequest(BaseModel):
    """Запрос на генерацию анализа"""
    prompt: str = Field(..., description="Текст для анализа", min_length=10, max_length=10000)
    max_tokens: Optional[int] = Field(800, ge=1, le=8000, description="Максимальное количество токенов в ответе")
    temperature: Optional[float] = Field(0.3, ge=0.0, le=2.0, description="Температура генерации")
    include_explanations: Optional[bool] = Field(True, description="Включать пояснения к рекомендациям")
    language: Optional[str] = Field("ru", description="Язык ответа")
    
    @validator('prompt')
    def validate_prompt(cls, v):
        """Валидация промпта"""
        # Проверяем минимальную осмысленную длину
        if len(v.strip()) < 50:
            raise ValueError('Текст договора слишком короткий. Минимальная длина - 50 символов.')
        
        # Проверяем, что текст содержит ключевые слова договора
        contract_keywords = ['договор', 'сторона', 'обязательство', 'срок', 'ответственность', 
                           'условие', 'пункт', 'статья', 'закон', 'право']
        
        text_lower = v.lower()
        if not any(keyword in text_lower for keyword in contract_keywords):
            raise ValueError('Текст не похож на договор. Проверьте содержимое.')
        
        return v.strip()
    
    @validator('language')
    def validate_language(cls, v):
        """Валидация языка"""
        allowed_languages = ['ru', 'en', 'kz']
        if v not in allowed_languages:
            raise ValueError(f'Неподдерживаемый язык. Доступные: {", ".join(allowed_languages)}')
        return v

class GenResponse(BaseModel):
    """Ответ с анализом договора"""
    text: str = Field(..., description="Текст анализа")
    analysis_id: Optional[str] = Field(None, description="Идентификатор анализа")
    processing_time: Optional[float] = Field(None, description="Время обработки в секундах")
    tokens_used: Optional[int] = Field(None, description="Количество использованных токенов")
    warnings: Optional[List[str]] = Field(None, description="Предупреждения по анализу")
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "Анализ выявил следующие риски...",
                "analysis_id": "analysis_12345",
                "processing_time": 2.5,
                "tokens_used": 450,
                "warnings": ["В тексте договора отсутствует указание на применимое право"]
            }
        }

class SearchRequest(BaseModel):
    """Запрос на поиск релевантных документов"""
    query: str = Field(..., description="Поисковый запрос", min_length=3, max_length=500)
    collection: str = Field(..., description="Коллекция для поиска", pattern="^(examples|laws|both)$")
    limit: Optional[int] = Field(5, ge=1, le=50, description="Количество результатов")
    
    @validator('collection')
    def validate_collection(cls, v):
        if v not in ['examples', 'laws', 'both']:
            raise ValueError('Коллекция должна быть: examples, laws или both')
        return v

class SearchResult(BaseModel):
    """Результат поиска"""
    text: str = Field(..., description="Текст документа")
    metadata: Dict[str, Any] = Field(..., description="Метаданные документа")
    score: Optional[float] = Field(None, description="Степень релевантности (0-1)")
    source: str = Field(..., description="Источник документа")
    
class SearchResponse(BaseModel):
    """Ответ на поисковый запрос"""
    results: List[SearchResult] = Field(..., description="Результаты поиска")
    total_found: int = Field(..., description="Всего найдено документов")
    query_time: float = Field(..., description="Время выполнения запроса в секундах")

class HealthResponse(BaseModel):
    """Ответ на health check"""
    status: str = Field(..., description="Статус сервиса")
    rag_examples_count: int = Field(..., description="Количество примеров в RAG")
    rag_laws_count: int = Field(..., description="Количество законов в RAG")
    llm_available: bool = Field(..., description="Доступность LLM сервиса")
    timestamp: datetime = Field(..., description="Время проверки")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }

class ErrorResponse(BaseModel):
    """Ответ с ошибкой"""
    error: str = Field(..., description="Текст ошибки")
    details: Optional[Dict[str, Any]] = Field(None, description="Детали ошибки")
    request_id: Optional[str] = Field(None, description="Идентификатор запроса")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }

class BatchGenRequest(BaseModel):
    """Пакетный запрос на генерацию"""
    prompts: List[str] = Field(..., description="Список текстов договоров", min_items=1, max_items=10)
    max_tokens: Optional[int] = Field(800, ge=1, le=8000)
    temperature: Optional[float] = Field(0.3, ge=0.0, le=2.0)
    
    @validator('prompts')
    def validate_prompts(cls, v):
        for i, prompt in enumerate(v):
            if len(prompt.strip()) < 50:
                raise ValueError(f'Текст договора #{i+1} слишком короткий. Минимальная длина - 50 символов.')
        return v

class BatchGenResponse(BaseModel):
    """Пакетный ответ"""
    results: List[GenResponse] = Field(..., description="Результаты анализа")
    total_time: float = Field(..., description="Общее время обработки в секундах")
    average_time: float = Field(..., description="Среднее время на один договор")

class CacheStats(BaseModel):
    """Статистика кэша"""
    hits: int = Field(..., description="Количество попаданий в кэш")
    misses: int = Field(..., description="Количество промахов кэша")
    size: int = Field(..., description="Текущий размер кэша")
    maxsize: Optional[int] = Field(None, description="Максимальный размер кэша")
    hit_rate: float = Field(..., description="Процент попаданий в кэш")
    
class ServiceStats(BaseModel):
    """Статистика сервиса"""
    requests_total: int = Field(..., description="Всего запросов")
    requests_successful: int = Field(..., description="Успешных запросов")
    requests_failed: int = Field(..., description="Неуспешных запросов")
    avg_processing_time: float = Field(..., description="Среднее время обработки")
    cache_stats: CacheStats = Field(..., description="Статистика кэша")
    uptime_seconds: float = Field(..., description="Время работы сервиса в секундах")
    last_error: Optional[str] = Field(None, description="Последняя ошибка")