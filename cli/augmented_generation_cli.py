import argparse
from lib.search_utils import load_movies
from lib.hybrid_search import HybridSearch
from ai_helper import generate_ai_answer

def main() -> None:
     parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
     subparsers = parser.add_subparsers(dest="command", help="Available commands")
     rag_parser = subparsers.add_parser("rag", help="Perform RAG (search + generate answer)")
     rag_parser.add_argument("query", type=str, help="Search query for RAG")
     
     summary_parser = subparsers.add_parser("summarize", help="Perform multi summarization")
     summary_parser.add_argument("query", type=str, help="Search query for RAG")
     summary_parser.add_argument("--limit", type=int, nargs='?', default=5, help="Number of search results to return")

     citation_parser = subparsers.add_parser("citations", help="Perform citations")
     citation_parser.add_argument("query", type=str, help="Search query for RAG")
     citation_parser.add_argument("--limit", type=int, nargs='?', default=5, help="Number of search results to return")

     question_parser = subparsers.add_parser("question", help="Perform questions")
     question_parser.add_argument("query", type=str, help="Search query for RAG")
     question_parser.add_argument("--limit", type=int, nargs='?', default=5, help="Number of search results to return")

     args = parser.parse_args()

     match args.command:
        case "rag":
            query = args.query
            documents = load_movies()
            hybrid_search = HybridSearch(documents=documents)
            docs = hybrid_search.rrf_search(query, 60,5)
            prompt = f"""You are a RAG agent for Hoopla, a movie streaming service.
                Your task is to provide a natural-language answer to the user's query based on documents retrieved during search.
                Provide a comprehensive answer that addresses the user's query.

                Query: {query}

                Documents:
                {docs}

                Answer:"""
            resp = generate_ai_answer(prompt)
            print("Search Results:")
            for result in docs:
                print(f"- {result['document']['title']}")
            print()
            print("RAG Response:")
            print(resp)
        case "summarize":
            query = args.query
            limit = args.limit
            documents = load_movies()
            hybrid_search = HybridSearch(documents=documents)
            results = hybrid_search.rrf_search(query, 60, limit)
            prompt = f"""Provide information useful to the query below by synthesizing data from multiple search results in detail.

                    The goal is to provide comprehensive information so that users know what their options are.
                    Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.

                    This should be tailored to Hoopla users. Hoopla is a movie streaming service.

                    Query: {query}

                    Search results:
                    {results}

                    Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:"""
            resp = generate_ai_answer(prompt)
            print("Search Results:")
            for result in results:
                print(f"- {result['document']['title']}")
            print()
            print("RAG Summary:")
            print(resp)
        case "citations":
            query = args.query
            limit = args.limit
            documents = load_movies()
            hybrid_search = HybridSearch(documents=documents)
            results = hybrid_search.rrf_search(query, 60, limit)
            prompt = f"""Answer the query below and give information based on the provided documents.

                The answer should be tailored to users of Hoopla, a movie streaming service.
                If not enough information is available to provide a good answer, say so, but give the best answer possible while citing the sources available.

                Query: {query}

                Documents:
                {results}

                Instructions:
                - Provide a comprehensive answer that addresses the query
                - Cite sources in the format [1], [2], etc. when referencing information
                - If sources disagree, mention the different viewpoints
                - If the answer isn't in the provided documents, say "I don't have enough information"
                - Be direct and informative

                Answer:"""
            resp = generate_ai_answer(prompt)
            print("Search Results:")
            for result in results:
                print(f"- {result['document']['title']}")
            print()
            print("RAG Answer:")
            print(resp)
        case "question":
            query = args.query
            limit = args.limit
            documents = load_movies()
            hybrid_search = HybridSearch(documents=documents)
            results = hybrid_search.rrf_search(query, 60, limit)
            prompt = f"""Answer the user's question based on the provided movies that are available on Hoopla, a streaming service.

                    Question: {query}

                    Documents:
                    {results}

                    Instructions:
                    - Answer questions directly and concisely
                    - Be casual and conversational
                    - Don't be cringe or hype-y
                    - Talk like a normal person would in a chat conversation

                    Answer:"""
            resp = generate_ai_answer(prompt)
            print("Search Results:")
            for result in results:
                print(f"- {result['document']['title']}")
            print()
            print("Answer:")
            print(resp)
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()