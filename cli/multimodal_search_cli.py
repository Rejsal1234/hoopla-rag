import argparse
import sys
from lib.multimodal_search import verify_image_embedding, image_search_command

def main() -> None:
    parser = argparse.ArgumentParser(description="Multimodal Search CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # command: verify_image_embedding
    verify_parser = subparsers.add_parser(
        "verify_image_embedding", 
        help="Verify image embedding generation and print its shape."
    )
    verify_parser.add_argument(
        "image_path", 
        help="Path to the image file to verify."
    )
    search_parser = subparsers.add_parser(
        "image_search",
        help="Search for movies with an image."
    )
    search_parser.add_argument(
        "image_path",
        help="Path to the image file to search with."
    )

    args = parser.parse_args()

    if args.command == "verify_image_embedding":
        verify_image_embedding(args.image_path)
    elif args.command == "image_search":
        results = image_search_command(args.image_path)
        for result in results:
            print(f"{result['title']} (Similarity: {result['score']:.3f})\n{result['description']}\n")

if __name__ == "__main__":
    main()