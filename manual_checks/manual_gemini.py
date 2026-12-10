
import os

from dotenv import load_dotenv
from google import genai


load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL")

if not api_key:
    raise ValueError("GEMINI_API_KEY was not found.")

if not model_name:
    raise ValueError("GEMINI_MODEL was not found.")

client = genai.Client(api_key=api_key)

response = client.models.generate_content(
    model=model_name,
    contents="Explain what Retrieval-Augmented Generation (RAG) is in two sentences.",
)

print(response.text)
