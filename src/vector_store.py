"""
ChromaDB vector store wrapper.
Handles all embedding indexing and semantic search.
"""
from typing import List, Dict
import chromadb
from chromadb.config import Settings
from src.config import CHROMA_DIR, CHROMA_COLLECTION


class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"}
        )

    def add(self, ids: List[str], embeddings: List[list],
            metadatas: List[Dict], documents: List[str]):
        """Add articles with pre-computed embeddings."""
        # ChromaDB ignores duplicates if same id exists — upsert
        self.collection.upsert(
            ids        = ids,
            embeddings = embeddings,
            metadatas  = metadatas,
            documents  = documents,
        )

    def search(self, query_text: str, n_results: int = 5,
               section: str = None) -> List[Dict]:
        """
        Semantic search over indexed articles.
        Returns list of dicts with title, section, date, url (from metadata).
        """
        from src.nlp_processor import generate_embeddings
        query_embedding = generate_embeddings([query_text])[0]

        where = {"section": section} if section else None

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results        = n_results,
            where            = where,
            include          = ["metadatas", "documents", "distances"],
        )

        output = []
        for i, (meta, doc, dist) in enumerate(zip(
            results["metadatas"][0],
            results["documents"][0],
            results["distances"][0],
        )):
            output.append({
                "rank":      i + 1,
                "title":     meta.get("title", ""),
                "section":   meta.get("section", ""),
                "date":      meta.get("published_at", ""),
                "snippet":   doc[:200],
                "similarity": round(1 - dist, 3),
            })
        return output

    def count(self) -> int:
        return self.collection.count()

    def search_as_string(self, query: str, n_results: int = 5) -> str:
        """Helper used by the LangChain agent tool — returns formatted string."""
        hits = self.search(query, n_results=n_results)
        if not hits:
            return "No relevant articles found."
        lines = [f"{h['rank']}. [{h['section'].upper()}] {h['title']} ({h['date'][:10]}) — similarity {h['similarity']}\n   {h['snippet']}..."
                 for h in hits]
        return "\n\n".join(lines)
