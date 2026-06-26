from ai_helper import generate_ai_answer_with_image
import argparse
from google.genai import types
import mimetypes

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--query", required=True)
    args = parser.parse_args()

    mime, _ = mimetypes.guess_type(args.image)
    mime = mime or "image/jpeg"
    with open(args.image, "rb") as f:
        image_data = f.read()
    system_prompt = """
        Given the included image and text query, rewrite the text query to improve search results from a movie database. Make sure to:
        - Synthesize visual and textual information
        - Focus on movie-specific details (actors, scenes, style, etc.)
        - Return only the rewritten query, without any additional commentary
    """
    parts = [
        system_prompt,
        types.Part.from_bytes(data=image_data, mime_type=mime),
        args.query.strip(),
    ]
    response = generate_ai_answer_with_image(parts)

    print(f"Rewritten query: {response.text.strip()}")
    if response.usage_metadata is not None:
        print(f"Total tokens:    {response.usage_metadata.total_token_count}")

if __name__ == "__main__":
    main()