import logging
import sys
import json
from typing import Dict, Any, Optional
from datetime import datetime
import traceback
from pathlib import Path

class JSONFormatter(logging.Formatter):
    """Форматтер для JSON логов"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    
    def format(self, record: logging.LogRecord) -> str:
        """Форматирование записи лога в JSON"""
        log_object = {
            'timestamp': datetime.utcnow().isoformat() + 'Z',
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
            'process_id': record.process,
            'thread_id': record.thread,
        }
        
        # Добавляем exception info если есть
        if record.exc_info:
            log_object['exception'] = {
                'type': record.exc_info[0].__name__,
                'message': str(record.exc_info[1]),
                'traceback': traceback.format_exception(*record.exc_info)
            }
        
        # Добавляем extra поля
        if hasattr(record, 'extra'):
            log_object.update(record.extra)
        
        return json.dumps(log_object, ensure_ascii=False)

class StructuredLogger(logging.Logger):
    """Кастомный логгер с поддержкой структурированного логирования"""
    
    def _log_with_extra(self, level, msg, args, exc_info=None, extra=None, **kwargs):
        """Расширенный метод логирования с поддержкой kwargs"""
        if extra is None:
            extra = {}
        
        # Добавляем kwargs в extra
        if kwargs:
            extra.update(kwargs)
        
        super()._log(level, msg, args, exc_info=exc_info, extra=extra)

class ContextFilter(logging.Filter):
    """Фильтр для добавления контекстной информации"""
    
    def __init__(self, service_name: str = "legal-rag-service"):
        super().__init__()
        self.service_name = service_name
        self.environment = "production"
    
    def filter(self, record: logging.LogRecord) -> bool:
        record.service_name = self.service_name
        record.environment = self.environment
        return True

def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    json_format: bool = False,
    service_name: str = "legal-rag-service"
) -> None:
    """
    Настройка системы логирования
    
    Args:
        level: Уровень логирования (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Путь к файлу логов (если None - только консоль)
        json_format: Использовать JSON формат
        service_name: Имя сервиса для логов
    """
    # Устанавливаем кастомный логгер
    logging.setLoggerClass(StructuredLogger)
    
    # Получаем корневой логгер
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))
    
    # Очищаем существующие обработчики
    root_logger.handlers.clear()
    
    # Создаем форматтер
    if json_format:
        formatter = JSONFormatter()
    else:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s '
            '[%(module)s:%(funcName)s:%(lineno)d]'
        )
    
    # Консольный обработчик
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    
    # Добавляем фильтр контекста
    context_filter = ContextFilter(service_name)
    console_handler.addFilter(context_filter)
    
    root_logger.addHandler(console_handler)
    
    # Файловый обработчик (если указан)
    if log_file:
        # Создаем директорию если не существует
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        file_handler.addFilter(context_filter)
        
        root_logger.addHandler(file_handler)
    
    # Настраиваем логирование для сторонних библиотек
    logging.getLogger("uvicorn").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    
    # Логируем информацию о настройке
    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized. Level: {level}, JSON format: {json_format}")

def get_logger(name: str) -> StructuredLogger:
    """
    Получение логгера с типизацией
    
    Args:
        name: Имя логгера
        
    Returns:
        StructuredLogger instance
    """
    return typing.cast(StructuredLogger, logging.getLogger(name))

class LogMiddleware:
    """Middleware для логирования HTTP запросов"""
    
    def __init__(self, app, logger_name: str = "http"):
        self.app = app
        self.logger = get_logger(logger_name)
    
    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return
        
        # Логируем начало запроса
        start_time = datetime.utcnow()
        
        # Создаем wrapper для send чтобы перехватить статус
        original_send = send
        
        async def send_wrapper(message):
            if message['type'] == 'http.response.start':
                # Логируем завершение запроса
                end_time = datetime.utcnow()
                duration = (end_time - start_time).total_seconds() * 1000
                
                self.logger.info(
                    "HTTP Request",
                    extra={
                        'method': scope.get('method'),
                        'path': scope.get('path'),
                        'query_string': scope.get('query_string', b'').decode(),
                        'status_code': message.get('status'),
                        'duration_ms': duration,
                        'client_ip': self._get_client_ip(scope)
                    }
                )
            
            await original_send(message)
        
        await self.app(scope, receive, send_wrapper)
    
    def _get_client_ip(self, scope) -> str:
        """Получение IP адреса клиента"""
        client = scope.get('client')
        if client:
            return client[0]
        return 'unknown'

class RequestContext:
    """Контекст для хранения информации о запросе"""
    
    def __init__(self):
        self._data = {}
    
    def set(self, key: str, value: Any):
        self._data[key] = value
    
    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)
    
    def clear(self):
        self._data.clear()

# Глобальный контекст запроса
_request_context = RequestContext()

def get_request_context() -> RequestContext:
    """Получение контекста текущего запроса"""
    return _request_context

def log_execution_time(logger_name: str = "performance"):
    """
    Декоратор для логирования времени выполнения функции
    
    Args:
        logger_name: Имя логгера для записи
    """
    def decorator(func):
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            logger = get_logger(logger_name)
            start_time = datetime.utcnow()
            
            try:
                result = await func(*args, **kwargs)
                return result
            finally:
                end_time = datetime.utcnow()
                duration = (end_time - start_time).total_seconds() * 1000
                
                logger.info(
                    f"Function {func.__name__} execution time",
                    extra={
                        'function': func.__name__,
                        'module': func.__module__,
                        'duration_ms': duration,
                        'success': True
                    }
                )
        
        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            logger = get_logger(logger_name)
            start_time = datetime.utcnow()
            
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                end_time = datetime.utcnow()
                duration = (end_time - start_time).total_seconds() * 1000
                
                logger.info(
                    f"Function {func.__name__} execution time",
                    extra={
                        'function': func.__name__,
                        'module': func.__module__,
                        'duration_ms': duration,
                        'success': True
                    }
                )
        
        return async_wrapper if asyncio.iscoroutinefunction(func) else sync_wrapper
    
    return decorator

# Импорт для аннотаций
import typing
from functools import wraps
import asyncio