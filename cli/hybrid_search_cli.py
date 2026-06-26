import argparse
from lib.hybrid_search import HybridSearch, normalize
from lib.search_utils import load_movies
from ai_helper import generate_ai_answer
import time
import json
from sentence_transformers import CrossEncoder, cross_encoder

def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparser = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparser.add_parser("normalize", help="Normalize the value of keyword search and semantic search scores to be between 0 and 1")
    normalize_parser.add_argument("scores", type=float, nargs="+", help="Space-separated list of scores to normalize (e.g. 0.5,0.8,0.3)")

    weighted_search_parser = subparser.add_parser("weighted-search", help="Perform a weighted search combining keyword search and semantic search scores")
    weighted_search_parser.add_argument("query", type=str, help="Search query")
    weighted_search_parser.add_argument("--alpha", type=float, nargs='?', default=0.5, help="Weight for keyword search score (between 0 and 1)")
    weighted_search_parser.add_argument("--limit", type=int, nargs='?', default=5, help="Number of search results to return")

    rrf_search_parser = subparser.add_parser("rrf-search", help="Perform a Reciprocal Rank Fusion (RRF) search combining keyword search and semantic search scores")
    rrf_search_parser.add_argument("query", type=str, help="Search query")
    rrf_search_parser.add_argument("--k", type=int, nargs='?', default=60, help="RRF k parameter")
    rrf_search_parser.add_argument("--limit", type=int, nargs='?', default=10, help="Number of search results to return")
    rrf_search_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], help="Query enhancement method")
    rrf_search_parser.add_argument("--rerank-method", type=str, choices=["individual", "batch", "cross_encoder"], help="Method to use for final reranking of results")
    rrf_search_parser.add_argument("--evaluate", action="store_true", help="LLM for evaluation")

    args = parser.parse_args()

    match args.command:
        case "normalize":
            scores = args.scores
            normalized_scores = normalize(scores)
            for s in normalized_scores:
                print(f"* {s:.4f}")
        case "weighted-search":
            query = args.query
            alpha = args.alpha
            limit = args.limit
            documents = load_movies()
            hybrid_search = HybridSearch(documents=documents)
            results = hybrid_search.weighted_search(query, alpha, limit)
            for result in results:
                print(f"{result['id']}. {result['document']['title']}\nHybrid Score: {result['hybrid_score']:.4f}\nBM25: {result['bm25_score']:.4f} Semantic: {result['semantic_score']:.4f}\n{result['document']['document']}")

        case "rrf-search":
            query = args.query
            if args.enhance and args.enhance != None:
                if args.enhance == "expand":
                    prompt = f"""Expand the user-provided movie search query below with related terms.
                    Add synonyms and related concepts that might appear in movie descriptions.
                    Keep expansions relevant and focused.
                    Output only the additional terms; they will be appended to the original query.

                    Examples:
                    - "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
                    - "action movie with bear" -> "action thriller bear chase fight adventure"
                    - "comedy with bear" -> "comedy funny bear humor lighthearted"

                    User query: "{query}"
                    """
                    query = generate_ai_answer(prompt)
                    print(f"Enhanced query ({args.enhance}): '{args.query}' -> '{query}'\n")
                if args.enhance == "rewrite":
                    prompt = f"""Rewrite the user-provided movie search query below to be more specific and searchable.
                    Consider:
                    - Common movie knowledge (famous actors, popular films)
                    - Genre conventions (horror = scary, animation = cartoon)
                    - Keep the rewritten query concise (under 10 words)
                    - It should be a Google-style search query, specific enough to yield relevant results
                    - Don't use boolean logic

                    Examples:
                    - "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
                    - "movie about bear in london with marmalade" -> "Paddington London marmalade"
                    - "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

                    If you cannot improve the query, output the original unchanged.
                    Output only the rewritten query text, nothing else.

                    User query: "{query}"
                    """
                    query = generate_ai_answer(prompt)
                    print(f"Enhanced query ({args.enhance}): '{args.query}' -> '{query}'\n")
                if args.enhance == "spell":
                    prompt = f"""Fix any spelling errors in the user-provided movie search query below.
                    Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.
                    Preserve punctuation and capitalization unless a change is required for a typo fix.
                    If there are no spelling errors, or if you're unsure, output the original query unchanged.
                    Output only the final query text, nothing else.
                    User query: "{query}"
                    """
                    query = generate_ai_answer(prompt)
                    print(f"Enhanced query ({args.enhance}): '{args.query}' -> '{query}'\n")
            k = args.k
            limit = args.limit
            documents = load_movies()
            hybrid_search = HybridSearch(documents=documents)
            if args.rerank_method == "batch":
                limit = limit * 5
                results = hybrid_search.rrf_search(query, k, limit)
                system_prompt = f"""Rank the movies listed below by relevance to the following search query.

                Query: "{query}"

                Movies:
                {[res['document'] for res in results[:limit]]}

                Return ONLY the movie IDs in order of relevance (best match first). Return a valid JSON list, nothing else.

                For example:
                [75, 12, 34, 2, 1]

                Ranking:"""
                score_text = generate_ai_answer(system_prompt)
                ids_score_array = json.loads(score_text)
                for i, doc_id in enumerate(ids_score_array[:limit]):
                    for result in results:
                        if result["id"] == doc_id:
                            print(f"{i + 1}. {result['document']['title']}\nRe-rank Score: {i+1}\nRRF Score: {result['rrf_score']:.3f}\nBM25 Rank: {result['bm25_rank']} Semantic Rank: {result['semantic_rank']}\n{result['document']['document']}")

            elif args.rerank_method == "individual":
                limit = limit * 5
                results = hybrid_search.rrf_search(query, k, limit)
                final_results = []
                for result in results:
                    doc = result["document"]
                    system_prompt = f"""Rate how well this movie matches the search query.

                    Query: "{query}"
                    Movie: {doc.get("title", "")} - {doc.get("document", "")}

                    Consider:
                    - Direct relevance to query
                    - User intent (what they're looking for)
                    - Content appropriateness

                    Rate 0-10 (10 = perfect match).
                    Output ONLY the number in your response, no other text or explanation.

                    Score:"""
                    score_text = generate_ai_answer(system_prompt)
                    result["Re-rank Score"] = float(score_text)
                    final_results.append(result)
                    time.sleep(0.5)  # To avoid hitting rate limits
                sorted_final_results = sorted(final_results, key=lambda x: x["Re-rank Score"], reverse=True)[:limit]
                print(f"Re-ranking top {limit} results using individual method...")
                print(f"Reciprocal Rank Fusion Results for '{query}' (k={k}):")
                for idx, result in enumerate(sorted_final_results):                    
                    print(f"{idx + 1}. {result['document']['title']}\nRe-rank Score: {result['Re-rank Score']:.3f}\nRRF Score: {result['rrf_score']:.3f}\nBM25 Rank: {result['bm25_rank']} Semantic Rank: {result['semantic_rank']}\n{result['document']['document']}")

            elif args.rerank_method == "cross_encoder":
                cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")
                limit = limit * 5
                results = hybrid_search.rrf_search(query, k, limit)
                pairs = [(query, res["document"]["title"] + " - " + res["document"]["document"]) for res in results]
                # `predict` returns a list of numbers, one for each pair
                scores = cross_encoder.predict(pairs)
                for i, result in enumerate(results):
                    result["Re-rank Score"] = scores[i]
                sorted_final_results = sorted(results, key=lambda x: x["Re-rank Score"], reverse=True)[:limit]
                print(f"Re-ranking top {limit} results using cross-encoder method...")
                print(f"Reciprocal Rank Fusion Results for '{query}' (k={k}):")
                for idx, result in enumerate(sorted_final_results):                    
                    print(f"{idx + 1}. {result['document']['title']}\nCross Encoder Score: {result['Re-rank Score']:.3f}\nRRF Score: {result['rrf_score']:.3f}\nBM25 Rank: {result['bm25_rank']} Semantic Rank: {result['semantic_rank']}\n{result['document']['document']}")
            else:
                results = hybrid_search.rrf_search(query, k, limit)
            for result in results:
                print(f"{result['id']}. {result['document']['title']}\nRRF Score: {result['rrf_score']:.4f}\nBM25 Rank: {result['bm25_rank']} Semantic Rank: {result['semantic_rank']}\n{result['document']['document']}")

            if args.evaluate:
                llm_system_prompt = f"""Rate how relevant each result is to this query on a 0-3 scale:

                Query: "{query}"

                Results:
                {chr(10).join(result['document']['title'] + " - " + result['document']['document'] for result in results)}

                Scale:
                3: Highly relevant
                2: Relevant
                1: Marginally relevant
                0: Not relevant

                Do NOT give any numbers other than 0, 1, 2, or 3.

                Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:

                [2, 0, 3, 2, 0, 1]"""
                score_text = generate_ai_answer(llm_system_prompt)
                scores = json.loads(score_text)
                for i, score in enumerate(scores):
                    print(f"{i+1}. {results[i]['document']['title']}: {score}/3")
                

        case _:
            parser.print_help()

if __name__ == "__main__":
    main()