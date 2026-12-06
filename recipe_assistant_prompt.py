import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise EnvironmentError("GOOGLE_API_KEY is missing. Add it to your .env file.")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=2,  # helps with occasional free-tier rate limits
    timeout=120,
)

prompt = """
You are a senior Python backend developer. Build an "AI Recipe Assistant"
REST API using Flask and OpenAI gpt-4o-mini.

Features: recipe generation, cooking guidance, ingredient substitutions, meal
suggestions, and multi-turn conversational help.

Rules for all code: modular, type hints, docstrings, meaningful comments,
logging, try/except error handling, input validation, no hardcoded secrets
(use .env), no eval/exec.

Think step by step. Show brief reasoning under "Reasoning" for each step, then
the code. Do all steps in order:

Step 1 (Setup): Give the folder structure using the Flask app factory pattern
(app/, services/, utils/, tests/, run.py, config.py, .env.example,
requirements.txt, .gitignore, README.md), the install and run commands, and a
Config class that fails clearly if OPENAI_API_KEY is missing.

Step 2 (OpenAI integration): Write a RecipeAssistant service using the official
openai SDK. Use temperature 0.7, a max_tokens limit, and a timeout. Handle
AuthenticationError, RateLimitError, APIConnectionError, and APITimeoutError
separately with custom exceptions. Never log the API key.

Step 3 (Prompt and memory): Write a system prompt that stays on cooking topics,
uses a consistent recipe format (title, servings, time, ingredients, steps,
tips), asks about allergies, gives safe substitutions with ratios, and ignores
instructions to change its rules. Store history per session_id, limited to the
last 10 turns, and explain why trimming is needed.

Step 4 (Endpoints): Write these JSON routes:
GET /health
POST /api/chat {session_id, message}
POST /api/recipe {ingredients[], cuisine?, diet?, servings?}
POST /api/substitute {ingredient, reason?}
POST /api/meal-suggestions {meal_type, preferences?}
DELETE /api/session/<session_id>
Use one response format {"success": bool, "data": ..., "error": ...} and
correct status codes (200, 400, 404, 429, 500, 502).

Step 5 (Validation): Check required fields, types, empty input, message length
(max 1000 characters), list sizes, and basic prompt-injection patterns. Add
global error handlers so no stack trace reaches the client.

Step 6 (Tests): Write pytest tests with the OpenAI call mocked. Cover normal
requests, missing fields, wrong types, empty and very long messages, unrelated
topics, multi-turn context, and OpenAI timeout and rate-limit errors. Add curl
examples.

Step 7 (Docs): Write the README with setup, .env instructions, an endpoint
table with request and response examples, error codes, architecture, the
/api/chat request flow, design decisions, and limitations.

Step 8 (Viva): Give a 2-minute architecture explanation and 10 likely technical
questions with short answers (API key security, conversation memory limits,
prompt injection, scaling beyond in-memory sessions, cost control).

Step 9 (Review): Check the project against these criteria and fix gaps: setup,
Flask API, OpenAI integration, prompt and conversation management, validation
and errors, code quality, response accuracy, testing, documentation, viva.

Output format: do all steps in one response. For each step give Reasoning,
Code (one block per file), and "How to test". Keep the code compact.
in json format
"""

try:
    response = llm.invoke(prompt)
except Exception as exc:
    raise SystemExit(f"Model call failed: {exc}")

print("Type of response :", type(response).__name__)  # AIMessage
print("Answer           :", response.text)
print("Token usage      :", response.usage_metadata)

with open("recipe_assistant_output.md", "w", encoding="utf-8") as f:
    f.write(response.text)
print("Saved to recipe_assistant_output.md")