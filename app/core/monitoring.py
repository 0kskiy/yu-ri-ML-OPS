from prometheus_client import Counter, Histogram, Gauge, Summary, generate_latest
from prometheus_client import REGISTRY, make_asgi_app
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
import time
import logging
from typing import Dict, Any, Optional, List
from datetime import datetime
import asyncio
from contextlib import asynccontextmanager
import psutil
import os

logger = logging.getLogger(__name__)

# ==================== PROMETHEUS METRICS ====================

# HTTP метрики
HTTP_REQUESTS_TOTAL = Counter(
    'http_requests_total',
    'Total HTTP requests',
    ['method', 'endpoint', 'status_code']
)

HTTP_REQUEST_DURATION = Histogram(
    'http_request_duration_seconds',
    'HTTP request duration in seconds',
    ['method', 'endpoint'],
    buckets=(0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0)
)

HTTP_REQUEST_SIZE = Histogram(
    'http_request_size_bytes',
    'HTTP request size in bytes',
    ['method', 'endpoint'],
    buckets=(100, 1000, 10000, 100000, 1000000)
)

HTTP_RESPONSE_SIZE = Histogram(
    'http_response_size_bytes',
    'HTTP response size in bytes',
    ['method', 'endpoint', 'status_code'],
    buckets=(100, 1000, 10000, 100000, 1000000)
)

# Бизнес-метрики
RAG_SEARCH_REQUESTS = Counter(
    'rag_search_requests_total',
    'Total RAG search requests',
    ['collection', 'status']
)

RAG_SEARCH_DURATION = Histogram(
    'rag_search_duration_seconds',
    'RAG search duration in seconds',
    ['collection'],
    buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0)
)

RAG_SEARCH_RESULTS = Histogram(
    'rag_search_results_count',
    'Number of results returned from RAG search',
    ['collection'],
    buckets=(1, 3, 5, 10, 20, 50)
)

LLM_REQUESTS = Counter(
    'llm_requests_total',
    'Total LLM API requests',
    ['model', 'status']
)

LLM_REQUEST_DURATION = Histogram(
    'llm_request_duration_seconds',
    'LLM request duration in seconds',
    ['model'],
    buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0)
)

LLM_TOKENS_USED = Counter(
    'llm_tokens_used_total',
    'Total tokens used in LLM requests',
    ['model', 'type']  # type: prompt, completion
)

LLM_RESPONSE_LENGTH = Histogram(
    'llm_response_length_chars',
    'LLM response length in characters',
    ['model'],
    buckets=(10, 100, 500, 1000, 2000, 5000, 10000)
)

# Метрики кэша
CACHE_HITS = Counter(
    'cache_hits_total',
    'Total cache hits',
    ['cache_type']
)

CACHE_MISSES = Counter(
    'cache_misses_total',
    'Total cache misses',
    ['cache_type']
)

CACHE_SIZE = Gauge(
    'cache_size_items',
    'Current cache size in items',
    ['cache_type']
)

# Системные метрики
GPU_MEMORY_USED = Gauge(
    'gpu_memory_used_bytes',
    'GPU memory used in bytes'
)

GPU_MEMORY_TOTAL = Gauge(
    'gpu_memory_total_bytes',
    'Total GPU memory in bytes'
)

GPU_UTILIZATION = Gauge(
    'gpu_utilization_percent',
    'GPU utilization percentage'
)

CPU_USAGE = Gauge(
    'cpu_usage_percent',
    'CPU usage percentage'
)

MEMORY_USAGE = Gauge(
    'memory_usage_bytes',
    'Memory usage in bytes'
)

MEMORY_TOTAL = Gauge(
    'memory_total_bytes',
    'Total memory in bytes'
)

DISK_USAGE = Gauge(
    'disk_usage_bytes',
    'Disk usage in bytes'
)

DISK_TOTAL = Gauge(
    'disk_total_bytes',
    'Total disk space in bytes'
)

# Бизнес метрики
CONTRACTS_ANALYZED = Counter(
    'contracts_analyzed_total',
    'Total number of contracts analyzed',
    ['analysis_type', 'result']  # result: success, failed, partial
)

AVERAGE_ANALYSIS_TIME = Summary(
    'average_analysis_time_seconds',
    'Average contract analysis time in seconds'
)

RISKS_IDENTIFIED = Histogram(
    'risks_identified_per_contract',
    'Number of risks identified per contract',
    buckets=(1, 3, 5, 10, 20, 50)
)

# ==================== MIDDLEWARE ====================

class MetricsMiddleware(BaseHTTPMiddleware):
    """Middleware для сбора HTTP метрик"""
    
    async def dispatch(self, request: Request, call_next):
        # Игнорируем метрики Prometheus и health checks
        if request.url.path in ['/metrics', '/health', '/favicon.ico']:
            return await call_next(request)
        
        start_time = time.time()
        
        # Измеряем размер запроса
        request_size = 0
        if hasattr(request, '_body'):
            request_size = len(request._body)
        
        try:
            response = await call_next(request)
            status_code = response.status_code
            
            # Измеряем размер ответа
            response_size = 0
            if hasattr(response, 'body'):
                response_size = len(response.body)
            
            duration = time.time() - start_time
            
            # Метки для метрик
            method = request.method
            endpoint = request.url.path
            
            # Регистрируем метрики
            HTTP_REQUESTS_TOTAL.labels(
                method=method,
                endpoint=endpoint,
                status_code=status_code
            ).inc()
            
            HTTP_REQUEST_DURATION.labels(
                method=method,
                endpoint=endpoint
            ).observe(duration)
            
            if request_size > 0:
                HTTP_REQUEST_SIZE.labels(
                    method=method,
                    endpoint=endpoint
                ).observe(request_size)
            
            if response_size > 0:
                HTTP_RESPONSE_SIZE.labels(
                    method=method,
                    endpoint=endpoint,
                    status_code=status_code
                ).observe(response_size)
            
            # Логируем медленные запросы
            if duration > 5.0:
                logger.warning(
                    f"Slow request: {method} {endpoint} took {duration:.2f}s",
                    extra={
                        'duration': duration,
                        'method': method,
                        'endpoint': endpoint,
                        'status_code': status_code
                    }
                )
            
            return response
            
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"Request failed: {str(e)}")
            
            # Регистрируем метрики для ошибок
            HTTP_REQUESTS_TOTAL.labels(
                method=request.method,
                endpoint=request.url.path,
                status_code=500
            ).inc()
            
            HTTP_REQUEST_DURATION.labels(
                method=request.method,
                endpoint=request.url.path
            ).observe(duration)
            
            raise

# ==================== METRICS MANAGER ====================

class MetricsManager:
    """Менеджер для работы с метриками"""
    
    def __init__(self, collect_system_metrics: bool = True):
        self.collect_system_metrics = collect_system_metrics
        self._monitoring_task: Optional[asyncio.Task] = None
        self._is_running = False
        
    async def start_monitoring(self, interval: int = 30):
        """Запуск сбора системных метрик"""
        if not self.collect_system_metrics:
            return
        
        self._is_running = True
        self._monitoring_task = asyncio.create_task(
            self._monitoring_loop(interval)
        )
        logger.info(f"Started system metrics collection (interval: {interval}s)")
    
    async def _monitoring_loop(self, interval: int):
        """Цикл сбора системных метрик"""
        while self._is_running:
            try:
                await self._collect_system_metrics()
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error collecting system metrics: {e}")
                await asyncio.sleep(interval)
    
    async def _collect_system_metrics(self):
        """Сбор системных метрик"""
        try:
            # CPU usage
            cpu_percent = psutil.cpu_percent(interval=0.1)
            CPU_USAGE.set(cpu_percent)
            
            # Memory usage
            memory = psutil.virtual_memory()
            MEMORY_USAGE.set(memory.used)
            MEMORY_TOTAL.set(memory.total)
            
            # Disk usage
            disk = psutil.disk_usage('/')
            DISK_USAGE.set(disk.used)
            DISK_TOTAL.set(disk.total)
            
            # GPU metrics (если доступно)
            try:
                import torch
                if torch.cuda.is_available():
                    gpu_memory_allocated = torch.cuda.memory_allocated()
                    gpu_memory_reserved = torch.cuda.memory_reserved()
                    
                    GPU_MEMORY_USED.set(gpu_memory_allocated)
                    GPU_MEMORY_TOTAL.set(torch.cuda.get_device_properties(0).total_memory)
                    
                    # Простая оценка утилизации GPU
                    # В реальном проекте нужно использовать nvidia-ml-py
                    GPU_UTILIZATION.set(50)  # Заглушка
                    
            except ImportError:
                pass
                
        except Exception as e:
            logger.error(f"Failed to collect system metrics: {e}")
    
    def record_rag_search(
        self,
        collection: str,
        duration: float,
        results_count: int,
        success: bool = True
    ):
        """Запись метрик поиска в RAG"""
        status = "success" if success else "error"
        
        RAG_SEARCH_REQUESTS.labels(
            collection=collection,
            status=status
        ).inc()
        
        if success:
            RAG_SEARCH_DURATION.labels(
                collection=collection
            ).observe(duration)
            
            RAG_SEARCH_RESULTS.labels(
                collection=collection
            ).observe(results_count)
    
    def record_llm_request(
        self,
        model: str,
        duration: float,
        prompt_tokens: int,
        completion_tokens: int,
        response_length: int,
        success: bool = True
    ):
        """Запись метрик запроса к LLM"""
        status = "success" if success else "error"
        
        LLM_REQUESTS.labels(
            model=model,
            status=status
        ).inc()
        
        if success:
            LLM_REQUEST_DURATION.labels(
                model=model
            ).observe(duration)
            
            LLM_TOKENS_USED.labels(
                model=model,
                type="prompt"
            ).inc(prompt_tokens)
            
            LLM_TOKENS_USED.labels(
                model=model,
                type="completion"
            ).inc(completion_tokens)
            
            LLM_RESPONSE_LENGTH.labels(
                model=model
            ).observe(response_length)
    
    def record_cache_access(
        self,
        cache_type: str,
        hit: bool,
        cache_size: Optional[int] = None
    ):
        """Запись метрик доступа к кэшу"""
        if hit:
            CACHE_HITS.labels(cache_type=cache_type).inc()
        else:
            CACHE_MISSES.labels(cache_type=cache_type).inc()
        
        if cache_size is not None:
            CACHE_SIZE.labels(cache_type=cache_type).set(cache_size)
    
    def record_contract_analysis(
        self,
        analysis_type: str,
        duration: float,
        risks_count: int,
        success: bool = True
    ):
        """Запись метрик анализа договора"""
        result = "success" if success else "failed"
        
        CONTRACTS_ANALYZED.labels(
            analysis_type=analysis_type,
            result=result
        ).inc()
        
        if success:
            AVERAGE_ANALYSIS_TIME.observe(duration)
            RISKS_IDENTIFIED.observe(risks_count)
    
    async def stop_monitoring(self):
        """Остановка сбора метрик"""
        self._is_running = False
        
        if self._monitoring_task:
            self._monitoring_task.cancel()
            try:
                await self._monitoring_task
            except asyncio.CancelledError:
                pass
        
        logger.info("Stopped system metrics collection")
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Получение сводки метрик"""
        # Здесь можно добавить логику агрегации метрик
        return {
            "timestamp": datetime.utcnow().isoformat(),
            "service": "legal-rag-service",
            "metrics_available": True
        }

# ==================== CONTEXT MANAGERS ====================

@asynccontextmanager
async def track_rag_search(collection: str):
    """Контекстный менеджер для отслеживания поиска в RAG"""
    start_time = time.time()
    success = False
    results_count = 0
    
    try:
        yield
        success = True
    except Exception as e:
        logger.error(f"RAG search failed: {e}")
        raise
    finally:
        duration = time.time() - start_time
        metrics_manager = get_metrics_manager()
        metrics_manager.record_rag_search(
            collection=collection,
            duration=duration,
            results_count=results_count,
            success=success
        )

@asynccontextmanager
async def track_llm_request(model: str = "deepseek-chat"):
    """Контекстный менеджер для отслеживания запросов к LLM"""
    start_time = time.time()
    success = False
    prompt_tokens = 0
    completion_tokens = 0
    response_length = 0
    
    try:
        yield {
            'set_tokens': lambda p, c: (
                prompt_tokens := p,
                completion_tokens := c
            ),
            'set_response_length': lambda l: (response_length := l)
        }
        success = True
    except Exception as e:
        logger.error(f"LLM request failed: {e}")
        raise
    finally:
        duration = time.time() - start_time
        metrics_manager = get_metrics_manager()
        metrics_manager.record_llm_request(
            model=model,
            duration=duration,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            response_length=response_length,
            success=success
        )

@asynccontextmanager
async def track_contract_analysis(analysis_type: str = "full"):
    """Контекстный менеджер для отслеживания анализа договора"""
    start_time = time.time()
    success = False
    risks_count = 0
    
    try:
        yield {
            'set_risks_count': lambda count: (risks_count := count)
        }
        success = True
    except Exception as e:
        logger.error(f"Contract analysis failed: {e}")
        raise
    finally:
        duration = time.time() - start_time
        metrics_manager = get_metrics_manager()
        metrics_manager.record_contract_analysis(
            analysis_type=analysis_type,
            duration=duration,
            risks_count=risks_count,
            success=success
        )

# ==================== UTILITIES ====================

def setup_metrics(app):
    """Настройка метрик для FastAPI приложения"""
    # Добавляем middleware для сбора HTTP метрик
    app.add_middleware(MetricsMiddleware)
    
    # Добавляем endpoint для Prometheus метрик
    metrics_app = make_asgi_app()
    
    @app.get("/metrics")
    async def metrics():
        """Endpoint для сбора метрик Prometheus"""
        return Response(
            content=generate_latest(REGISTRY),
            media_type="text/plain"
        )
    
    @app.get("/metrics/summary")
    async def metrics_summary(metrics_manager: MetricsManager = Depends(get_metrics_manager)):
        """Сводка метрик в JSON формате"""
        return metrics_manager.get_metrics_summary()
    
    logger.info("Metrics setup completed")

# ==================== GLOBALS ====================

_metrics_manager: Optional[MetricsManager] = None

def get_metrics_manager() -> MetricsManager:
    """Получение глобального менеджера метрик"""
    global _metrics_manager
    
    if _metrics_manager is None:
        _metrics_manager = MetricsManager()
    
    return _metrics_manager

async def init_metrics_manager(collect_system_metrics: bool = True):
    """Инициализация менеджера метрик"""
    global _metrics_manager
    
    if _metrics_manager is None:
        _metrics_manager = MetricsManager(collect_system_metrics)
        await _metrics_manager.start_monitoring()
    
    return _metrics_manager

async def shutdown_metrics_manager():
    """Завершение работы менеджера метрик"""
    global _metrics_manager
    
    if _metrics_manager is not None:
        await _metrics_manager.stop_monitoring()
        _metrics_manager = None

# ==================== CUSTOM METRICS ====================

def create_custom_metric(
    name: str,
    metric_type: str,
    description: str,
    labels: Optional[List[str]] = None
):
    """Создание кастомной метрики"""
    
    if labels is None:
        labels = []
    
    metric_types = {
        'counter': Counter,
        'gauge': Gauge,
        'histogram': Histogram,
        'summary': Summary
    }
    
    if metric_type not in metric_types:
        raise ValueError(f"Unsupported metric type: {metric_type}")
    
    metric_class = metric_types[metric_type]
    
    # Проверяем, не существует ли уже такая метрика
    if name in REGISTRY._names_to_collectors:
        return REGISTRY._names_to_collectors[name]
    
    return metric_class(
        name,
        description,
        labels
    )

class BusinessMetrics:
    """Класс для бизнес-метрик"""
    
    def __init__(self):
        self.contract_analysis_time = create_custom_metric(
            'business_contract_analysis_time_seconds',
            'histogram',
            'Time spent analyzing contracts',
            ['contract_type', 'complexity']
        )
        
        self.risks_by_type = create_custom_metric(
            'business_risks_by_type_total',
            'counter',
            'Risks identified by type',
            ['risk_type', 'severity']
        )
        
        self.recommendations_accepted = create_custom_metric(
            'business_recommendations_accepted_total',
            'counter',
            'Recommendations accepted by clients',
            ['recommendation_type']
        )
    
    def record_risk(self, risk_type: str, severity: str = "medium"):
        """Запись выявленного риска"""
        self.risks_by_type.labels(
            risk_type=risk_type,
            severity=severity
        ).inc()
    
    def record_recommendation_accepted(self, recommendation_type: str):
        """Запись принятой рекомендации"""
        self.recommendations_accepted.labels(
            recommendation_type=recommendation_type
        ).inc()

# Глобальный инстанс бизнес-метрик
business_metrics = BusinessMetrics()

# ==================== DEPENDENCY ====================

try:
    from fastapi import Depends
except ImportError:
    pass
else:
    async def get_business_metrics() -> BusinessMetrics:
        """Зависимость для получения бизнес-метрик"""
        return business_metrics