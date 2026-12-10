import os

from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

model_name = os.getenv("GEMINI_MODEL")

response = client.models.generate_content(
    model=model_name,
    contents="Explain RAG in two sentences.",
    config=types.GenerateContentConfig(
        response_mime_type="application/json",
    ),
)

print(response.text)