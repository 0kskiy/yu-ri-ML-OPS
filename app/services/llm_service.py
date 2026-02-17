import aiohttp
from fastapi import HTTPException
import logging
from typing import Optional

logger = logging.getLogger(__name__)

class LLMService:
    def __init__(self, api_key: str, timeout: int = 300):
        self.api_key = api_key
        self.timeout = timeout
        self.session: Optional[aiohttp.ClientSession] = None
    
    async def initialize(self):
        """Инициализация HTTP сессии"""
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        self.session = aiohttp.ClientSession(timeout=timeout)
        logger.info("✓ LLM service initialized")
    
    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 4096,
        temperature: float = 0.3
    ) -> str:
        """Генерация текста через DeepSeek API"""
        if not self.session:
            raise HTTPException(status_code=503, detail="LLM service not initialized")
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        
        try:
            async with self.session.post(
                "https://api.deepseek.com/v1/chat/completions",
                headers=headers,
                json=payload
            ) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    logger.error(f"DeepSeek API error: {resp.status} - {error_text}")
                    raise HTTPException(
                        status_code=resp.status,
                        detail=f"LLM API error: {error_text}"
                    )
                
                result = await resp.json()
                return result["choices"][0]["message"]["content"]
                
        except aiohttp.ClientError as e:
            logger.error(f"Network error: {e}")
            raise HTTPException(status_code=503, detail="Network error")
        except asyncio.TimeoutError:
            logger.error("Request timeout")
            raise HTTPException(status_code=504, detail="Request timeout")
    
    async def close(self):
        """Закрытие сессии"""
        if self.session:
            await self.session.close()
            self.session = None
            logger.info("LLM service closed")