from fastapi import APIRouter, Depends, HTTPException
from typing import Optional

from schemas import GenRequest, GenResponse, GenRequestRAG, GenResponseRAG, RerankResponse, RerankRequest, RerankItem
from dependencies import get_rag_service, get_llm_service, get_rerank_service
from config import settings
import logging
router = APIRouter()
logger = logging.getLogger(__name__)

@router.post("/rerank", response_model=RerankResponse)
async def rerank_documents(
    request: RerankRequest,
    rerank_service = Depends(get_rerank_service)
):
    """
    Переранжирование документов относительно запроса
    """
    try:
        reranked_docs = await rerank_service.rerank_batch(
            query=request.query,
            documents=request.documents,
            instruction='Ты юрист, который должен сопоставить выражение с законом',
            batch_size=request.batch_size or settings.rerank_batch_size
        )
        
        # Конвертация в формат ответа
        items = [
            RerankItem(
                document=doc,
                score=score,
                rank=idx + 1
            )
            for idx, (doc, score) in enumerate(reranked_docs)
        ]
        
        return RerankResponse(
            query=request.query,
            items=items,
            count=len(items)
        )
        
    except Exception as e:
        logger.error(f"Reranking failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Reranking failed: {str(e)}"
        )

@router.post("/generate_RAG", response_model=GenResponseRAG)
async def generate_RAG(
    request: GenRequestRAG,
    rag_service=Depends(get_rag_service),
):
    """Генерация RAG обогащения промпта"""
    # Валидация длины промпта
    if len(request.prompt) > settings.max_prompt_length:
        raise HTTPException(
            status_code=400,
            detail=f"Prompt too long. Max length: {settings.max_prompt_length}"
        )
    try:
        examples, laws = await rag_service.search(
            query=request.prompt,
            n_examples=2,
            n_laws=3
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Search failed: {str(e)}"
        )
    
    # Форматирование контекста
    laws, examples = rag_service.format_context(
        examples=examples['metadatas'][0],
        laws=laws['metadatas'][0],
        return_raw=True
    )
    logger.info(laws)
    return GenResponseRAG(examples=examples, laws=laws)

@router.post("/generate", response_model=GenResponse)
async def generate(
    request: GenRequest,
    rag_service=Depends(get_rag_service),
    llm_service=Depends(get_llm_service)
):
    """Генерация анализа договора"""
    # Валидация длины промпта
    if len(request.prompt) > settings.max_prompt_length:
        raise HTTPException(
            status_code=400,
            detail=f"Prompt too long. Max length: {settings.max_prompt_length}"
        )
    
    # Поиск релевантного контекста
    try:
        examples, laws = await rag_service.search(
            query=request.prompt,
            n_examples=2,
            n_laws=3
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Search failed: {str(e)}"
        )
    
    # Форматирование контекста
    context = rag_service.format_context(
        examples=examples['metadatas'][0],
        laws=laws['metadatas'][0]
    )
    
    # Создание промпта
    system_prompt = "Ты юрист-эксперт. Анализируй договоры, находи риски и давай рекомендации."
    user_prompt = rag_service.prompt_templates.create_analysis_prompt(
        context=context,
        contract_text=request.prompt
    )
    
    # Генерация ответа
    try:
        response = await llm_service.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=request.max_tokens or settings.default_max_tokens,
            temperature=request.temperature or settings.default_temperature
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Generation failed: {str(e)}"
        )
    
    return GenResponse(text=response)

@router.get("/health")
async def health_check(
    rag_service=Depends(get_rag_service),
    llm_service=Depends(get_llm_service)
):
    """Health check endpoint"""
    return {
        "status": "healthy",
        "rag_examples_count": rag_service.examples_store.count(),
        "rag_laws_count": rag_service.laws_store.count(),
        "llm_available": llm_service.session is not None
    }

@router.get("/metrics")
async def get_metrics():
    """Метрики для Prometheus"""
    # Здесь можно добавить кастомные метрики
    return {
        "service": "legal-rag",
        "version": "1.0.0"
    }