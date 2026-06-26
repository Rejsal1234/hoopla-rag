import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY environment variable not set")

client = genai.Client(api_key=api_key)

def generate_ai_answer(prompt: str) -> str:
    res = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=prompt
    )
    return res.text


def generate_ai_answer_with_image(prompt) -> str:
    res = client.models.generate_content(
        model="gemma-4-31b-it",
        contents=prompt
    )
    return res