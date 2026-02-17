import json
import pandas as pd
from typing import List, Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)

class DataLoader:
    def __init__(self, jsonl_file: str, collection_type: str):
        self.jsonl_file = jsonl_file
        self.collection_type = collection_type
    
    def load(self) -> Tuple[List[str], List[Dict], List[str]]:
        """Загружает данные из JSONL файла"""
        try:
            df = pd.read_json(self.jsonl_file, lines=True)
        except Exception as e:
            logger.error(f"Error reading {self.jsonl_file}: {e}")
            raise
        
        documents = []
        metadatas = []
        ids = []
        
        for idx, row in df.iterrows():
            doc = self._format_document(row)
            metadata = self._extract_metadata(row)
            
            documents.append(doc)
            metadatas.append(metadata)
            ids.append(f"{self.collection_type}_{idx}")
        
        return documents, metadatas, ids
    
    def _format_document(self, row: pd.Series) -> str:
        """Форматирует документ для индексирования"""
        if self.collection_type == "examples":
            return f"{row.get('input', '')} {row.get('output', '')}"
        else:
            # Для законов
            parts = ["Из документа"]
            metadata = row.get('metadata', {})
            
            for field in ['file_source', 'chapter', 'article', 'point']:
                if metadata.get(field):
                    parts.append(metadata[field])
            
            formatted = ", ".join(filter(None, parts))
            return f"{formatted} --- {row.get('text', '')}"
    
    def _extract_metadata(self, row: pd.Series) -> Dict[str, Any]:
        """Извлекает метаданные"""
        if self.collection_type == "examples":
            return {
                'input': row.get('input', ''),
                'output': row.get('output', '')
            }
        else:
            return {
                'text': self._format_document(row),
                'source': row.get('metadata', {}).get('file_source', ''),
                'chapter': row.get('metadata', {}).get('chapter', ''),
                'article': row.get('metadata', {}).get('article', ''),
                'point': row.get('metadata', {}).get('point', '')
            }