import chromadb
from chromadb.utils import embedding_functions
import torch
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

class RAGVectorStore:
    def __init__(
        self,
        embedder,
        db_path: str,
        collection_name: str
    ):
        self.embedder = embedder
        self.collection_name = collection_name
        
        # Создаем функцию эмбеддингов
        class EmbeddingFunction(embedding_functions.EmbeddingFunction):
            def __init__(self, model):
                self.model = model
            
            def __call__(self, texts: List[str]) -> List[List[float]]:
                with torch.inference_mode():
                    embeddings = self.model.encode(
                        texts,
                    )
                return embeddings.cpu().numpy().tolist()
        
        # Подключаемся к ChromaDB
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=EmbeddingFunction(self.embedder)
        )
    
    def is_empty(self) -> bool:
        """Проверяет, пуста ли коллекция"""
        return self.collection.count() == 0
    
    def add_documents(
        self,
        documents: List[str],
        metadatas: List[Dict],
        ids: List[str],
        batch_size: int = 100
    ):
        """Добавляет документы батчами"""
        for i in range(0, len(documents), batch_size):
            batch_end = min(i + batch_size, len(documents))
            
            self.collection.add(
                documents=documents[i:batch_end],
                metadatas=metadatas[i:batch_end],
                ids=ids[i:batch_end]
            )
        
        logger.info(f"Added {len(documents)} documents to {self.collection_name}")
    
    def search(
        self,
        query: str,
        n_results: int = 3,
        include: List[str] = None
    ) -> Dict[str, Any]:
        """Поиск похожих документов"""
        if include is None:
            include = ["metadatas", "documents", "distances"]
        
        return self.collection.query(
            query_texts=[query],
            n_results=n_results,
            include=include
        )
    
    def count(self) -> int:
        """Количество документов в коллекции"""
        return self.collection.count()