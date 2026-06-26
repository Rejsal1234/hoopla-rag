import argparse
import json

from lib.hybrid_search import HybridSearch
from lib.search_utils import load_movies

def main():
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )

    args = parser.parse_args()
    limit = args.limit

    # run evaluation logic here
    golden_dataset = json.load(open("data/golden_dataset.json"))
    documents = load_movies()
    hybrid_search = HybridSearch(documents=documents)
    print(f"k={limit}")
    for test_case in golden_dataset["test_cases"]:
        query = test_case["query"]
        relevant_docs = test_case["relevant_docs"]
        results = hybrid_search.rrf_search(query, limit=limit, k=60)
        total_result = len(results)
        relevant_docs_retrieved = sum(1 for result in results if result["document"]["title"] in relevant_docs)
        precision = relevant_docs_retrieved / total_result if total_result > 0 else 0
        recall = relevant_docs_retrieved / len(relevant_docs) if len(relevant_docs) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        print(f"- Query: {query}")
        print(f"  - Precision@{limit}: {precision:.4f}")
        print(f"  - Recall@{limit}: {recall:.4f}")
        print(f"  - F1 Score: {f1:.4f}")
        print(f"  - Retrieved: {', '.join(result['document']['title'] for result in results)}")
        print(f"  - Relevant: {', '.join(relevant_docs)}")

if __name__ == "__main__":
    main()