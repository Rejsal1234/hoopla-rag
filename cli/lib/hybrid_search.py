import os

from .keyword_search import InvertedIndex
from .semantic_search import ChunkedSemanticSearch

class HybridSearch:
    def __init__(self, documents):
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)
        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query, limit):
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query, alpha, limit=5):
        bm25_results = self._bm25_search(query, limit*500)
        semantic_results = self.semantic_search.search_chunks(query, limit*500)
        
        # Normalize scores
        normalized_bm25_scores = normalize([score for _, score in bm25_results])
        normalized_semantic_scores = normalize([res["score"] for res in semantic_results])
        
        # Create mapping from document ID to BM25 score
        bm25_score_map = {doc_id: normalized_bm25_scores[i] for i, (doc_id, _) in enumerate(bm25_results)}
        
        # Combine results
        hybrid_score_dict = {}
        for i, item in enumerate(semantic_results):
            doc_id = item["id"]
            bm25_score = bm25_score_map.get(doc_id, 0.0)  # Default to 0 if not in BM25 results
            semantic_score = normalized_semantic_scores[i]
            
            hybrid_score_dict[doc_id] = {
                "id": doc_id,
                "document": item,
                "semantic_score": semantic_score,
                "bm25_score": bm25_score,
                "hybrid_score": hybrid_score(bm25_score, semantic_score, alpha)
            }
        
        sorted_results = sorted(hybrid_score_dict.values(), key=lambda x: x["hybrid_score"], reverse=True)
        return sorted_results[:limit]




    def rrf_search(self, query, k, limit=10):
        bm25_results = self._bm25_search(query, limit*500)
        semantic_results = self.semantic_search.search_chunks(query, limit*500)
        rrf_score_dict = {}
        for i, item in enumerate(semantic_results):
            doc_id = item["id"]
            bm25_rank = next((rank for rank, (d_id, _) in enumerate(bm25_results) if d_id == doc_id), None)
            semantic_rank = i
            
            if bm25_rank is not None:
                rrf_score_dict[doc_id] = {
                    "id": doc_id,
                    "document": item,
                    "semantic_rank": semantic_rank,
                    "bm25_rank": bm25_rank,
                    "rrf_score": rrf_score(bm25_rank, k) + rrf_score(semantic_rank, k)
                }
        return sorted(rrf_score_dict.values(), key=lambda x: x["rrf_score"], reverse=True)[:limit]
        
    


def normalize(scores):
    min_score = min(scores)
    max_score = max(scores)
    if max_score - min_score == 0:
        normalized_scores = [1.0 for _ in scores]
    else:
        normalized_scores = [(s - min_score) / (max_score - min_score) for s in scores]
    return normalized_scores

def hybrid_score(bm25_score, semantic_score, alpha=0.5):
    return alpha * bm25_score + (1 - alpha) * semantic_score

def rrf_score(rank, k=60):
    if rank is None:
        return 0.0
    return 1 / (k + rank)