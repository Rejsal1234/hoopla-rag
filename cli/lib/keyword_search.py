import os
import pickle
import string
from collections import defaultdict, Counter
import math

from nltk.stem import PorterStemmer

from .search_utils import (
    CACHE_DIR,
    DEFAULT_SEARCH_LIMIT,
    BM25_K1,
    BM25_B,
    load_movies,
    load_stopwords,
)

stemmer = PorterStemmer()


class InvertedIndex:
    def __init__(self) -> None:
        self.index = defaultdict(set)
        self.docmap: dict[int, dict] = {}
        self.doc_lengths: dict[int, int] = {}
        self.term_frequencies: dict[int, Counter] = {}
        self.index_path = os.path.join(CACHE_DIR, "index.pkl")
        self.docmap_path = os.path.join(CACHE_DIR, "docmap.pkl")
        self.doc_lengths_path = os.path.join(CACHE_DIR, "doc_lengths.pkl")
        self.term_frequencies_path = os.path.join(CACHE_DIR, "term_frequencies.pkl")

    def build(self) -> None:
        movies = load_movies()
        for m in movies:
            doc_id = m["id"]
            doc_description = f"{m['title']} {m['description']}"
            self.docmap[doc_id] = m
            self.__add_document(doc_id, doc_description)

    def save(self) -> None:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(self.index_path, "wb") as f:
            pickle.dump(self.index, f)
        with open(self.docmap_path, "wb") as f:
            pickle.dump(self.docmap, f)
        with open(self.term_frequencies_path, "wb") as f:
            pickle.dump(self.term_frequencies, f)
        with open(self.doc_lengths_path, "wb") as f:
            pickle.dump(self.doc_lengths, f)

    def load(self) -> None:
        with open(self.index_path, "rb") as f:
            self.index = pickle.load(f)
        with open(self.docmap_path, "rb") as f:
            self.docmap = pickle.load(f)
        with open(self.term_frequencies_path, "rb") as f:
            self.term_frequencies = pickle.load(f)
        with open(self.doc_lengths_path, "rb") as f:
            self.doc_lengths = pickle.load(f)

    def get_documents(self, term: str) -> list[int]:
        doc_ids = self.index.get(term, set())
        return sorted(list(doc_ids))
    
    def get_document(self, doc_id: int) -> dict:
        return self.docmap.get(doc_id, {})

    def get_tf(self, doc_id, term) -> int:
        tokenized_term = tokenize_text(term)
        if len(tokenized_term) == 0:
            return 0
        if len(tokenized_term) > 1:
            raise ValueError(f"Term '{term}' tokenized to multiple tokens: {tokenized_term}")
        term = tokenized_term[0]
        return self.term_frequencies.get(doc_id, Counter()).get(term, 0)
    
    def get_idf(self, term: str) -> float:
        tokenize_term = tokenize_text(term)
        if len(tokenize_term) == 0:
            return 0.0
        if len(tokenize_term) > 1:
            raise ValueError(f"Term '{term}' tokenized to multiple tokens: {tokenize_term}")
        term = tokenize_term[0]
        doc_count = len(self.docmap)
        term_doc_count = len(self.get_documents(term))
        return math.log((doc_count + 1) / (term_doc_count + 1))
    
    def get_bm25_idf(self, term: str) -> float:
        tokenize_term = tokenize_text(term)
        if len(tokenize_term) == 0:
            return 0.0
        if len(tokenize_term) > 1:
            raise ValueError(f"Term '{term}' tokenized to multiple tokens: {tokenize_term}")
        term = tokenize_term[0]
        doc_count = len(self.docmap)
        term_doc_count = len(self.get_documents(term))
        return math.log((doc_count - term_doc_count + 0.5) / (term_doc_count + 0.5) + 1)

    def get_bm25_tf(self, doc_id, term, k1=BM25_K1, b=BM25_B) -> float:
        tf = self.get_tf(doc_id, term)
        avg_doc_length = self.__get_avg_doc_length()
        doc_length = self.doc_lengths.get(doc_id, 0)
        length_norm = 1 - b + b * (doc_length / avg_doc_length)
        return (tf * (k1 + 1)) / (tf + k1 * length_norm)
    
    def bm25(self, doc_id, term) -> float:
        bm_tf = self.get_bm25_tf(doc_id, term)
        bm_idf = self.get_bm25_idf(term)
        return bm_tf * bm_idf
    
    def bm25_search(self, query, limit) -> list[tuple[int, float]]:
        tokens = tokenize_text(query)
        scores = defaultdict(float)
        for token in tokens:
            for doc_id in self.get_documents(token):
                scores[doc_id] += self.bm25(doc_id, token)

        ranked_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked_docs[:limit]

    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = tokenize_text(text)
        if doc_id not in self.term_frequencies:
            self.term_frequencies[doc_id] = Counter()
        for token in tokens:
            self.term_frequencies[doc_id][token] += 1
        for token in set(tokens):
            self.index[token].add(doc_id)
        self.doc_lengths[doc_id] = len(tokens)
    
    def __get_avg_doc_length(self) -> float:
        if not self.doc_lengths:
            return 0.0
        if len(self.doc_lengths) == 0:
            return 0.0
        return sum(self.doc_lengths.values()) / len(self.doc_lengths)


def build_command() -> None:
    idx = InvertedIndex()
    idx.build()
    idx.save()

def tf_command(doc_id: int, term: str) -> int:
    idx = InvertedIndex()
    idx.load()
    return idx.get_tf(doc_id, term)

def idf_command(term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    return idx.get_idf(term)


def tfidf_command(doc_id: int, term: str) -> float:
    tf = tf_command(doc_id, term)
    idf = idf_command(term)
    return tf * idf

def bm25_idf_command(term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    return idx.get_bm25_idf(term)

def bm25_tf_command(doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B) -> float:
    idx = InvertedIndex()
    idx.load()
    return idx.get_bm25_tf(doc_id, term, k1, b)

def bm25search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[tuple[int, float]]:
    idx = InvertedIndex()
    idx.load()
    return idx.bm25_search(query, limit)

def get_document_command(doc_id: int) -> dict:
    idx = InvertedIndex()
    idx.load()
    return idx.get_document(doc_id)

def search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    idx = InvertedIndex()
    idx.load()
    query_tokens = tokenize_text(query)
    seen, results = set(), []
    for query_token in query_tokens:
        matching_doc_ids = idx.get_documents(query_token)
        for doc_id in matching_doc_ids:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            doc = idx.docmap[doc_id]
            results.append(doc)
            if len(results) >= limit:
                return results

    return results


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text


def tokenize_text(text: str) -> list[str]:
    text = preprocess_text(text)
    tokens = text.split()
    valid_tokens = [token for token in tokens if token]
    stop_words = load_stopwords()
    filtered_words = [word for word in valid_tokens if word not in stop_words]
    stemmed_words = [stemmer.stem(word) for word in filtered_words]
    return stemmed_words
