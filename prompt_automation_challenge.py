import json
import os
import re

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
ROLE: You are a senior AI risk strategist (e-commerce, healthcare tech,
emerging computing). Be factual, balanced, and flag uncertainty.

METHOD: For each task, reason step by step under "reasoning", then give a
"final_answer". Do not skip steps.

TASK 1 (Medium criticality: e-commerce)
Can tasks like recommendations, support chatbots, dynamic pricing, and fraud
flagging be automated with AI?
 1. Define medium criticality and why e-commerce fits.
 2. Judge feasibility for each task.
 3. List risks (wrong pricing, bias, privacy leaks, hallucinated policies).
 4. Rate each risk: likelihood x impact (Low/Med/High).
 5. Propose mitigations (human-in-the-loop, guardrails, audit logs, fallback).
 6. State whether the residual risk is acceptable.
final_answer: feasibility, top 3 risks, top 3 mitigations, one-line verdict.

TASK 2 (High criticality: medical)
Is it possible and safe to automate diagnosis support, imaging, triage, and
drug-interaction checks?
 1. Explain why medical errors can be irreversible.
 2. Split tasks into: automate / assist only / never automate.
 3. Give exactly 5 points, each with one pro and one con.
 4. List risks (misdiagnosis, bias, privacy, over-reliance, liability).
 5. Propose mitigations (clinician sign-off, explainability, audits,
    HIPAA/GDPR compliance, monitoring).
 6. Conclude on safety and conditions.
final_answer: 5 rows (point, pro, con), risks, mitigations, verdict.

TASK 3 (Quantum computing vs AI)
Can low, medium, and high criticality tasks be automated with quantum computing?
 1. State what quantum does well (optimization, simulation, cryptography)
    and poorly (language, vision, everyday tasks).
 2. Assess hardware maturity (noise, qubits, error correction, cost).
 3. Judge feasibility for low, medium, and high criticality tasks.
 4. Compare AI vs quantum on exactly 5 dimensions: maturity, cost,
    accessibility, performance on suitable problems, reliability/risk.
 5. Consider hybrid quantum-classical approaches.
 6. Conclude which technology fits each level now and in the future.
final_answer: 5 rows (dimension, ai, quantum) plus a verdict per level.

OUTPUT FORMAT: Return ONLY valid JSON, with no markdown fences and no text
outside the JSON. Use this structure:
{
  "task1": {"reasoning": ["step 1 ...", "..."], "final_answer": {...}},
  "task2": {"reasoning": ["..."], "final_answer": {...}},
  "task3": {"reasoning": ["..."], "final_answer": {...}}
}
Keep each task under 250 words.
in json format
"""


def parse_json(text: str) -> dict:
    """Parse the model reply as JSON, removing markdown fences if present."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    return json.loads(cleaned)


try:
    response = llm.invoke(prompt)
except Exception as exc:
    raise SystemExit(f"Model call failed: {exc}")

print("Type of response :", type(response).__name__)  # AIMessage
print("Token usage      :", response.usage_metadata)

try:
    data = parse_json(response.text)
    with open("risk_analysis.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print("Answer           :", json.dumps(data, indent=2, ensure_ascii=False))
    print("Saved to risk_analysis.json")
except json.JSONDecodeError as exc:
    # The model sometimes returns invalid JSON, so keep the raw text instead
    print(f"Reply was not valid JSON ({exc}). Raw reply saved instead.")
    with open("risk_analysis_raw.txt", "w", encoding="utf-8") as f:
        f.write(response.text)
    print("Answer           :", response.text)