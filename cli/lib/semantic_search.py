from sentence_transformers import SentenceTransformer
import numpy as np
import os
from .search_utils import load_movies, SCORE_PRECISION
import re
import json



class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.embeddings = None
        self.documents = None
        self.document_map = []
        self.model = SentenceTransformer(model_name)

    def generate_embedding(self, text: str) -> np.ndarray:
        if text is None or text.strip() == "":
            raise ValueError("Input text cannot be empty or None")
        return self.model.encode([text])[0]
    

    def build_embeddings(self, documents: list[dict]) -> None:
        self.documents = documents
        self.document_map = {doc['id']: doc for doc in documents}
        movie_strings = [f"{doc['title']}: {doc['description']}" for doc in documents]
        self.embeddings = self.model.encode(movie_strings, show_progress_bar=True)
        np.save("cache/movie_embeddings.npy", self.embeddings)
        return self.embeddings
    
    def load_or_create_embeddings(self, documents) -> np.ndarray:
        self.documents = documents
        self.document_map = {doc['id']: doc for doc in documents}
        if os.path.exists("cache/movie_embeddings.npy"):
            self.embeddings = np.load("cache/movie_embeddings.npy")

        if self.embeddings is not None and len(self.embeddings) == len(documents):
            return self.embeddings
        else:
            return self.build_embeddings(documents)
    
    def search(self, query, limit):
        if self.embeddings is None:
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")
        
        query_embedding = self.generate_embedding(query)
        similarities = [(cosine_similarity(query_embedding, doc_emb), self.documents[index]) for index, doc_emb in enumerate(self.embeddings)]
        sorted_similarities = sorted(similarities, key=lambda x: x[0], reverse=True)
        return [{"score": sim[0], "title": sim[1]['title'], "description": sim[1]['description']} for sim in sorted_similarities[:limit]]
    


class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None

    def build_chunk_embeddings(self, documents):
        self.documents = documents
        self.document_map = {doc['id']: doc for doc in documents}
        chunks:list[str] = []
        chunks_metadata:list[dict] = []
        for idx, doc in enumerate(documents):
            if 'description' not in doc or doc['description'] is None or not doc['description'].strip():
                continue
            doc_chunks = semantic_chunk(doc['description'])
            for i, chunk in enumerate(doc_chunks):
                chunks.append(chunk)
                chunks_metadata.append({"movie_idx": idx, "chunk_idx": i, "total_chunks": len(doc_chunks)})

        self.chunk_embeddings = self.model.encode(chunks, show_progress_bar=True)
        np.save("cache/chunk_embeddings.npy", self.chunk_embeddings)
        self.chunk_metadata = chunks_metadata
        with open("cache/chunk_metadata.json", "w") as f:
            json.dump({"chunks": self.chunk_metadata, "total_chunks": len(chunks)}, f, indent=2)
        return self.chunk_embeddings
    
    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {doc['id']: doc for doc in documents}
        if os.path.exists("cache/chunk_embeddings.npy") and os.path.exists("cache/chunk_metadata.json"):
            self.chunk_embeddings = np.load("cache/chunk_embeddings.npy")
            with open("cache/chunk_metadata.json", "r") as f:
                metadata = json.load(f)
                self.chunk_metadata = metadata["chunks"]
            return self.chunk_embeddings
        else:
            return self.build_chunk_embeddings(documents)

    def search_chunks(self, query: str, limit: int = 10) -> list[dict]:
        if self.chunk_embeddings is None:
            raise ValueError("No chunk embeddings loaded. Call `load_or_create_chunk_embeddings` first.")
        
        query_embedding = self.generate_embedding(query)
        chunk_score:list[dict] = []
        movie_scores:dict[int, float] = {}
        for index, chunk_emb in enumerate(self.chunk_embeddings):
            similarity = cosine_similarity(query_embedding, chunk_emb)
            chunk_score.append({
                "score": similarity,
                "movie_idx": self.chunk_metadata[index]["movie_idx"],
                "chunk_idx": self.chunk_metadata[index]["chunk_idx"],
            })
            movie_idx = self.chunk_metadata[index]["movie_idx"]
            if movie_idx not in movie_scores:
                movie_scores[movie_idx] = 0.0
            if similarity > movie_scores[movie_idx]:
                movie_scores[movie_idx] = similarity

        sorted_movies = sorted(movie_scores.items(), key=lambda x: x[1], reverse=True)
        results = []
        for movie_idx, score in sorted_movies[:limit]:
            doc = self.documents[movie_idx]
            doc_id = doc["id"]
            title = doc.get("title", "")
            document = doc.get("description", "")
            metadata = doc.get("metadata", {})
            results.append({
                "id": doc_id,
                "title": title,
                "document": document[:100],
                "score": round(score, SCORE_PRECISION),
                "metadata": metadata or {}
            })
        return results

def verify_model():
    semantic_search = SemanticSearch()
    print(f"Model loaded: {semantic_search.model}")
    print(f"Max sequence length: {semantic_search.model.max_seq_length}")


def embed_text(text):
    semantic_search = SemanticSearch()
    embedding = semantic_search.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")

def verify_embeddings():
    semantic_search = SemanticSearch()
    documents = load_movies()
    embeddings = semantic_search.load_or_create_embeddings(documents)
    print(f"Number of docs:   {len(documents)}")
    print(f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions")

def embed_query_text(query):
    semantic_search = SemanticSearch()
    embedding = semantic_search.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 5 dimensions: {embedding[:5]}")
    print(f"Shape: {embedding.shape}")

def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)


def semantic_chunk(
    text: str,
    max_chunk_size: int = 4,
    overlap: int = 1,
) -> list[str]:
    text = text.strip()
    if not text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text)

    if len(sentences) == 1 and not text.endswith((".", "!", "?")):
        sentences = [text]

    chunks = []
    i = 0
    n_sentences = len(sentences)

    while i < n_sentences:
        chunk_sentences = sentences[i : i + max_chunk_size]
        if chunks and len(chunk_sentences) <= overlap:
            break

        cleaned_sentences = []
        for chunk_sentence in chunk_sentences:
            cleaned_sentences.append(chunk_sentence.strip())
        if not cleaned_sentences:
            continue
        chunk = " ".join(cleaned_sentences)
        chunks.append(chunk)
        i += max_chunk_size - overlap

    return chunks
    # splitted_doc = re.split(r'(?<=[.!?])\s+', text)
    # splitted_doc = [chunk for chunk in splitted_doc if chunk.strip()]
    # chunks = [" ".join(splitted_doc[i:i + max_chunk_size]) for i in range(0, len(splitted_doc), max(1, min(max_chunk_size - overlap, max_chunk_size)))]
    # return chunks
