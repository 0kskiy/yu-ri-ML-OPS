import asyncio
import hashlib
import json
import time
from typing import Any, Optional, Dict, List, Union
from functools import wraps, lru_cache
import logging
from datetime import datetime, timedelta
import pickle

try:
    import redis.asyncio as redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None

logger = logging.getLogger(__name__)

class CacheBackend:
    """Абстрактный класс для бэкендов кэша"""
    
    async def get(self, key: str) -> Optional[Any]:
        raise NotImplementedError
    
    async def set(self, key: str, value: Any, ttl: Optional[int] = None):
        raise NotImplementedError
    
    async def delete(self, key: str):
        raise NotImplementedError
    
    async def exists(self, key: str) -> bool:
        raise NotImplementedError
    
    async def clear(self):
        raise NotImplementedError
    
    async def keys(self, pattern: str = "*") -> List[str]:
        raise NotImplementedError

class MemoryCacheBackend(CacheBackend):
    """In-memory кэш с TTL поддержкой"""
    
    def __init__(self):
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._cleanup_task: Optional[asyncio.Task] = None
    
    async def initialize(self):
        """Запускает задачу очистки просроченных записей"""
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
    
    async def _cleanup_loop(self):
        """Фоновая задача очистки просроченных записей"""
        while True:
            try:
                await self._cleanup_expired()
                await asyncio.sleep(60)  # Проверка каждую минуту
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Cache cleanup error: {e}")
                await asyncio.sleep(60)
    
    async def _cleanup_expired(self):
        """Очистка просроченных записей"""
        now = time.time()
        expired_keys = []
        
        for key, entry in self._cache.items():
            if entry['expires_at'] and entry['expires_at'] < now:
                expired_keys.append(key)
        
        for key in expired_keys:
            del self._cache[key]
        
        if expired_keys:
            logger.debug(f"Cleaned up {len(expired_keys)} expired cache entries")
    
    async def get(self, key: str) -> Optional[Any]:
        entry = self._cache.get(key)
        if not entry:
            return None
        
        # Проверяем TTL
        if entry['expires_at'] and entry['expires_at'] < time.time():
            del self._cache[key]
            return None
        
        return entry['value']
    
    async def set(self, key: str, value: Any, ttl: Optional[int] = None):
        expires_at = time.time() + ttl if ttl else None
        
        self._cache[key] = {
            'value': value,
            'expires_at': expires_at,
            'created_at': time.time()
        }
    
    async def delete(self, key: str):
        if key in self._cache:
            del self._cache[key]
    
    async def exists(self, key: str) -> bool:
        entry = self._cache.get(key)
        if not entry:
            return False
        
        if entry['expires_at'] and entry['expires_at'] < time.time():
            del self._cache[key]
            return False
        
        return True
    
    async def clear(self):
        self._cache.clear()
    
    async def keys(self, pattern: str = "*") -> List[str]:
        # Простая реализация pattern matching
        import fnmatch
        return [k for k in self._cache.keys() if fnmatch.fnmatch(k, pattern)]
    
    async def shutdown(self):
        """Остановка фоновых задач"""
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass

class RedisCacheBackend(CacheBackend):
    """Redis бэкенд для кэша"""
    
    def __init__(self, redis_url: str = "redis://localhost:6379", **kwargs):
        if not REDIS_AVAILABLE:
            raise RuntimeError("Redis is not available. Install with: pip install redis")
        
        self.redis_url = redis_url
        self.kwargs = kwargs
        self.client: Optional[redis.Redis] = None
    
    async def initialize(self):
        """Инициализация Redis клиента"""
        self.client = redis.Redis.from_url(
            self.redis_url,
            decode_responses=False,  # Получаем байты для pickle
            **self.kwargs
        )
        await self.client.ping()
        logger.info(f"Connected to Redis at {self.redis_url}")
    
    async def get(self, key: str) -> Optional[Any]:
        try:
            data = await self.client.get(key)
            if data:
                return pickle.loads(data)
            return None
        except Exception as e:
            logger.error(f"Redis get error: {e}")
            return None
    
    async def set(self, key: str, value: Any, ttl: Optional[int] = None):
        try:
            data = pickle.dumps(value)
            if ttl:
                await self.client.setex(key, ttl, data)
            else:
                await self.client.set(key, data)
        except Exception as e:
            logger.error(f"Redis set error: {e}")
    
    async def delete(self, key: str):
        try:
            await self.client.delete(key)
        except Exception as e:
            logger.error(f"Redis delete error: {e}")
    
    async def exists(self, key: str) -> bool:
        try:
            return await self.client.exists(key) > 0
        except Exception as e:
            logger.error(f"Redis exists error: {e}")
            return False
    
    async def clear(self):
        try:
            await self.client.flushdb()
        except Exception as e:
            logger.error(f"Redis clear error: {e}")
    
    async def keys(self, pattern: str = "*") -> List[str]:
        try:
            keys = await self.client.keys(pattern)
            return [k.decode('utf-8') for k in keys]
        except Exception as e:
            logger.error(f"Redis keys error: {e}")
            return []
    
    async def shutdown(self):
        """Закрытие Redis соединения"""
        if self.client:
            await self.client.close()

class CacheManager:
    """Менеджер кэша с поддержкой нескольких бэкендов"""
    
    def __init__(self, backend: str = "memory", **kwargs):
        self.backend_type = backend
        self.backend: Optional[CacheBackend] = None
        self.kwargs = kwargs
        
        # Статистика
        self.stats = {
            'hits': 0,
            'misses': 0,
            'sets': 0,
            'deletes': 0
        }
    
    async def initialize(self):
        """Инициализация бэкенда кэша"""
        if self.backend_type == "redis":
            self.backend = RedisCacheBackend(**self.kwargs)
        else:
            self.backend = MemoryCacheBackend()
        
        await self.backend.initialize()
        logger.info(f"Cache initialized with {self.backend_type} backend")
    
    def _make_key(self, func_name: str, args: tuple, kwargs: dict) -> str:
        """Создание ключа кэша из аргументов функции"""
        # Создаем хэш из аргументов
        key_data = {
            'func': func_name,
            'args': args,
            'kwargs': kwargs
        }
        
        # Сериализуем в JSON для хэширования
        key_str = json.dumps(key_data, sort_keys=True, default=str)
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def cached(self, ttl: Optional[int] = None, key_prefix: str = ""):
        """
        Декоратор для кэширования результатов функции
        
        Args:
            ttl: Время жизни кэша в секундах
            key_prefix: Префикс для ключей кэша
        """
        def decorator(func):
            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                if self.backend is None:
                    # Если кэш не инициализирован, просто выполняем функцию
                    return await func(*args, **kwargs)
                
                # Создаем ключ кэша
                cache_key = f"{key_prefix}:{self._make_key(func.__name__, args, kwargs)}"
                
                # Пытаемся получить из кэша
                cached_result = await self.backend.get(cache_key)
                if cached_result is not None:
                    self.stats['hits'] += 1
                    return cached_result
                
                # Если нет в кэше, выполняем функцию
                self.stats['misses'] += 1
                result = await func(*args, **kwargs)
                
                # Сохраняем в кэш
                if result is not None:
                    await self.backend.set(cache_key, result, ttl)
                    self.stats['sets'] += 1
                
                return result
            
            @wraps(func)
            def sync_wrapper(*args, **kwargs):
                # Для синхронных функций (в этом проекте не используется)
                raise NotImplementedError("Sync functions not supported. Use async functions.")
            
            return async_wrapper if asyncio.iscoroutinefunction(func) else sync_wrapper
        
        return decorator
    
    async def get(self, key: str) -> Optional[Any]:
        """Получение значения по ключу"""
        return await self.backend.get(key) if self.backend else None
    
    async def set(self, key: str, value: Any, ttl: Optional[int] = None):
        """Установка значения"""
        if self.backend:
            await self.backend.set(key, value, ttl)
            self.stats['sets'] += 1
    
    async def delete(self, key: str):
        """Удаление значения"""
        if self.backend:
            await self.backend.delete(key)
            self.stats['deletes'] += 1
    
    async def exists(self, key: str) -> bool:
        """Проверка существования ключа"""
        return await self.backend.exists(key) if self.backend else False
    
    async def clear(self):
        """Очистка всего кэша"""
        if self.backend:
            await self.backend.clear()
    
    async def get_stats(self) -> Dict[str, Any]:
        """Получение статистики кэша"""
        total = self.stats['hits'] + self.stats['misses']
        hit_rate = self.stats['hits'] / total if total > 0 else 0
        
        stats = {
            'hits': self.stats['hits'],
            'misses': self.stats['misses'],
            'sets': self.stats['sets'],
            'deletes': self.stats['deletes'],
            'hit_rate': hit_rate,
            'backend_type': self.backend_type
        }
        
        # Добавляем размер кэша для memory бэкенда
        if self.backend_type == "memory" and isinstance(self.backend, MemoryCacheBackend):
            stats['size'] = len(self.backend._cache)
        
        return stats
    
    async def shutdown(self):
        """Остановка менеджера кэша"""
        if self.backend and hasattr(self.backend, 'shutdown'):
            await self.backend.shutdown()

# Глобальный инстанс менеджера кэша
cache_manager = CacheManager()

def get_cache_key_for_embedding(text: str) -> str:
    """Создание ключа кэша для эмбеддингов"""
    text_hash = hashlib.md5(text.encode('utf-8')).hexdigest()
    return f"embedding:{text_hash}"

def get_cache_key_for_search(collection: str, query: str, limit: int) -> str:
    """Создание ключа кэша для поисковых запросов"""
    query_hash = hashlib.md5(f"{collection}:{query}:{limit}".encode('utf-8')).hexdigest()
    return f"search:{query_hash}"

def get_cache_key_for_generation(prompt: str, max_tokens: int, temperature: float) -> str:
    """Создание ключа кэша для генерации"""
    prompt_hash = hashlib.md5(prompt.encode('utf-8')).hexdigest()
    return f"generation:{prompt_hash}:{max_tokens}:{temperature}"