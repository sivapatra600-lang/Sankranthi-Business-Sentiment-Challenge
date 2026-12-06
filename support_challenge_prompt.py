import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise EnvironmentError("GOOGLE_API_KEY is missing. Add it to your .env file.")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=2,
    timeout=120,
)

prompt = """
You are a senior data scientist and full-stack developer. Build an end-to-end
solution for the "Customer Support Ticket" challenge using the Kaggle dataset
suraj520/customer-support-ticket-dataset (columns: Ticket ID, Customer Name,
Customer Email, Customer Age, Customer Gender, Product Purchased,
Date of Purchase, Ticket Type, Ticket Subject, Ticket Description,
Ticket Status, Resolution, Ticket Priority, Ticket Channel,
First Response Time, Time to Resolution, Customer Satisfaction Rating).

Note: First Response Time and Time to Resolution are datetime values, not
duration text. Convert them to hours and state your assumption.

Requirements:
1. Complete solution with ML models and a basic frontend.
2. Deployed on GitHub Pages (github.io), which is static hosting, so no
   Python server. Train in Python, export the model to JSON, and run
   predictions in the browser with JavaScript.
3. All code must be placed in a GitHub repository.

Think step by step. Show your reasoning under "Reasoning" before each part of
the final answer, and do not skip any step.

Step 1: Understand the data.
Explain what each column means, which columns have missing values and why
(for example, open tickets have no rating or resolution time), and which
columns are personal data or cause data leakage and must be dropped.

Step 2: Define the ML problems.
Cover customer satisfaction prediction (classification, closed tickets only),
resolution time prediction (regression), and customer segmentation
(clustering). For each, state the target, the input features, and the
evaluation metric.

Step 3: Plan the preprocessing.
Describe date parsing, time conversion to hours, categorical encoding, and
TF-IDF on subject and description. The JavaScript TF-IDF must match sklearn
exactly, including L2 normalization. Explain how to avoid leakage and how to
handle unseen categories.

Step 4: Choose the models.
Compare simple options (logistic regression, ridge, KMeans) with complex ones
(random forest). Choose models that can be exported to JSON and run in
JavaScript, and justify the choice. Use cross-validation and compare against
a baseline. If the data is synthetic and scores are near random, say so
honestly.

Step 5: Design the export and frontend.
Explain how model coefficients, encoders, and vocabulary are saved in
model.json. Design a simple form (product, ticket type, channel, priority,
subject, description) that shows the predicted satisfaction, estimated
resolution time, and customer segment. Include input validation, safe DOM
updates (textContent, not innerHTML), and an error message if the model file
fails to load.

Step 6: Plan testing and deployment.
Describe a test that checks Python and JavaScript predictions match. Give the
repository structure, git commands, and the GitHub Pages setting (main branch,
/docs folder).

Step 7: Review.
Check the plan against the evaluation criteria (end-to-end ML and frontend,
live on github.io, code on GitHub) and list any risks or gaps.

Output format:
- "Reasoning" for each step
- "Final Answer": the complete code in separate file blocks (preprocess.py,
  train.py, export_model.py, index.html, app.js, style.css, README.md),
  followed by setup and deployment instructions
- Use clean code style, error handling, logging, and no hardcoded secrets
"""

try:
    response = llm.invoke(prompt)
except Exception as exc:
    raise SystemExit(f"Model call failed: {exc}")

print("Type of response :", type(response).__name__)  # AIMessage
print("Answer           :", response.text)
print("Token usage      :", response.usage_metadata)

with open("support_challenge_output.md", "w", encoding="utf-8") as f:
    f.write(response.text)
print("Saved to support_challenge_output.md")