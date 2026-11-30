"""RAG Multi-Level Knowledge Retrieval Service."""
from typing import Dict, Any
from nutrify.rag import MultiLevelFoodRAG

class RetrievalService:
    def __init__(self):
        self.rag = MultiLevelFoodRAG()

    def search(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        return {
            "level_1_identity": self.rag.retrieve_level_1_identity(query, top_k=top_k),
            "level_2_recipe": self.rag.retrieve_level_2_recipe(query, top_k=top_k),
            "level_3_nutrition": self.rag.retrieve_level_3_nutrition(query, top_k=top_k),
            "level_4_knowledge": self.rag.retrieve_level_4_knowledge(query, top_k=top_k),
        }
