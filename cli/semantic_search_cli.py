#!/usr/bin/env python3

import argparse
from lib.semantic_search import verify_embeddings, verify_model, embed_text, embed_query_text, SemanticSearch, ChunkedSemanticSearch, semantic_chunk
from lib.search_utils import load_movies
import re

def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="Verify that the semantic search index is built and can be loaded")
    
    embed_text_parser = subparsers.add_parser("embed_text", help="Generate embedding for a given text")
    embed_text_parser.add_argument("text", type=str, help="Text to generate embedding for")

    subparsers.add_parser("verify_embeddings", help="Verify that embeddings can be generated and loaded")

    embedquery_parser = subparsers.add_parser("embedquery", help="Generate embedding for a search query")
    embedquery_parser.add_argument("query", type=str, help="Search query to generate embedding for")

    search_parser = subparsers.add_parser("search", help="Search movies using semantic search")
    search_parser.add_argument("query", type=str, help="Search query")
    search_parser.add_argument("--limit", type=int, nargs='?', default=5, help="Number of search results to return")

    chunks_parser = subparsers.add_parser("chunk", help="Create the text chunks for all movies")
    chunks_parser.add_argument("text", type=str, help="Text to chunk (e.g. movie description)")
    chunks_parser.add_argument("--chunk-size", type=int, nargs='?', default=200, help="Number of characters per chunk")
    chunks_parser.add_argument("--overlap", type=int, nargs='?', default=50, help="Number of overlapping characters between chunks")

    semantic_chunk_parser = subparsers.add_parser("semantic_chunk", help="Create the text chunks for all movies using semantic chunking")
    semantic_chunk_parser.add_argument("text", type=str, help="Text to chunk (e.g. movie description)")
    semantic_chunk_parser.add_argument("--max-chunk-size", type=int, nargs='?', default=4, help="Maximum number of characters per chunk")
    semantic_chunk_parser.add_argument("--overlap", type=int, nargs='?', default=0, help="Number of overlapping characters between chunks")

    subparsers.add_parser("embed_chunks", help="Generate embeddings for text chunks of all movies")

    search_chunked_parser = subparsers.add_parser("search_chunked", help="Search movies using chunked semantic search")
    search_chunked_parser.add_argument("query", type=str, help="Search query")
    search_chunked_parser.add_argument("--limit", type=int, nargs='?', default=5, help="Number of search results to return")

    args = parser.parse_args()

    

    match args.command:
        case "verify":
            verify_model()
        case "embed_text":
            embed_text(args.text)
        case "verify_embeddings":
            verify_embeddings()
        case "embedquery":
            embed_query_text(args.query)
        case "search":
            semantic_search = SemanticSearch()
            documents = load_movies()
            semantic_search.load_or_create_embeddings(documents)
            results = semantic_search.search(args.query, args.limit)
            for result in results:
                print(f"{result['title']} (score: {result['score']:.4f})\n{result['description']}\n")
        case "chunk":
            splitted_doc = args.text.split()
            chunks = [" ".join(splitted_doc[max(0, i-args.overlap):i + args.chunk_size]) for i in range(0, len(splitted_doc), args.chunk_size)]
            print(f"Chunking {len(args.text)} characters")
            for i, chunk in enumerate(chunks, 1):
                print(f"{i}. {chunk}")
        case "semantic_chunk":
            chunks = semantic_chunk(args.text, max_chunk_size=args.max_chunk_size, overlap=args.overlap)
            print(f"Semantically chunking {len(args.text)} characters")
            for i, chunk in enumerate(chunks, 1):
                print(f"{i}. {chunk}")
        case "embed_chunks":
            chunked_search = ChunkedSemanticSearch()
            documents = load_movies()
            chunk_embeddings = chunked_search.load_or_create_chunk_embeddings(documents)
            print(f"Generated {len(chunk_embeddings)} chunked embeddings")
        case "search_chunked":
            chunked_search = ChunkedSemanticSearch()
            documents = load_movies()
            chunked_search.load_or_create_chunk_embeddings(documents)
            results = chunked_search.search_chunks(args.query, args.limit)
            for i, result in enumerate(results,1):
                print(f"\n{i}. {result['title']} (score: {result['score']:.4f})")
                print(f"   {result['document']}...")
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()