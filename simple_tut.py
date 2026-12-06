import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = "gemini-2.5-flash"
api_key = os.getenv("GOOGLE_API_KEY")
temperature = 0.1
llm= ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=temperature,
        max_retries=2,  # helps with occasional free-tier rate limits
    )


response = llm.invoke( """
You are a senior ML engineer and full-stack developer. Build a complete end-to-end solution for the "Customer Support Challenge" and walk me through it in the steps below. Give complete, runnable code for each step.

DATASET
Customer Support Ticket Dataset (Kaggle: suraj520/customer-support-ticket-dataset).
Columns: Ticket ID, Customer Name, Customer Email, Customer Age, Customer Gender, Product Purchased, Date of Purchase, Ticket Type, Ticket Subject, Ticket Description, Ticket Status, Resolution, Ticket Priority, Ticket Channel, First Response Time, Time to Resolution, Customer Satisfaction Rating.

GOALS
1. Predict customer satisfaction (1-5, closed tickets only)
2. Predict ticket resolution time (closed tickets only)
3. Segment customers by ticket type, issue and satisfaction

REQUIREMENTS
- ML models plus a basic frontend
- Deployed on GitHub Pages (github.io), which is static hosting only. So: train in Python, export models to JSON, run inference in the browser with plain JavaScript. No backend.
- Code pushed to a public GitHub repo with a README, then submitted

RULES
- Python (pandas, scikit-learn); frontend in plain HTML/CSS/JS, Chart.js via CDN allowed
- Split train/test before fitting anything; use sklearn Pipelines to avoid leakage
- Always compare against a baseline and report results honestly, even if scores are weak

STEPS
1. SETUP: Repo structure (data/, notebooks/, src/, models/, docs/ as the Pages source, README.md, requirements.txt, .gitignore) and git commands.
2. EDA: Check shape, dtypes, missing values, duplicates. Explain why Resolution, Time to Resolution and Satisfaction are null for non-closed tickets. Plot distributions and satisfaction/resolution time by type, priority and channel. Check descriptions for placeholder text like {product_purchased}. Test whether features have real signal (correlation, chi-square, ANOVA) and summarize findings.
3. PREPROCESSING (src/preprocess.py): Parse dates; engineer purchase month, day of week, age bucket, description length and word count; TF-IDF (max 300 features) on Subject + Description; convert response and resolution times to hours; drop identifiers. Build closed-ticket subsets. Exclude leakage columns and explain why. Use a ColumnTransformer pipeline.
4. MODELS (src/train.py):
   - Satisfaction: LogisticRegression, RandomForest, GradientBoosting vs majority-class baseline, plus a binary version (satisfied >= 4)
   - Resolution time: Ridge, RandomForestRegressor, GradientBoostingRegressor vs mean baseline
   - Segmentation: KMeans, k chosen by silhouette and elbow, with readable cluster labels
   Use an 80/20 split, 5-fold CV and a small GridSearchCV. Report accuracy, macro-F1, confusion matrix, MAE, RMSE, R2 and silhouette. Save metrics to models/metrics.json and plots to docs/assets/. Say plainly if models don't beat baselines.
5. EXPORT (src/export_models.py): Export models as JSON to docs/models/ (coefficients, intercepts, scaler values, one-hot categories, TF-IDF vocabulary and idf weights, KMeans centroids). If a tree ensemble exceeds 2 MB, use the best linear model instead. Add a Node.js test confirming JS predictions match sklearn on 20 rows.
6. FRONTEND (docs/index.html, style.css, app.js): Responsive single page with four tabs:
   - Predict: form (product, ticket type, priority, channel, age, gender, subject, description, purchase date) showing predicted satisfaction with probability bar chart, predicted resolution time in hours, and customer segment
   - Insights: charts of tickets by type, priority and channel, plus average satisfaction and resolution time
   - Model Performance: table of models vs baselines with an honest limitations note
   - About: dataset link, method, GitHub link
   Everything runs client-side, uses relative paths so it works at https://username.github.io/repo-name/, and handles loading and error states.
7. TESTING: Checklist and scripts covering the parity test, 5 sample inputs including edge cases (empty description, unseen product, age 18 and 90), no console errors or broken links, and no absolute paths that break under the Pages sub-path.
8. DEPLOY AND SUBMIT: Commands to commit and push, and steps to enable Pages (Settings > Pages > Deploy from branch > main > /docs). Write the final README with problem statement, approach, repo structure, results table with honest interpretation, live demo link, reproduction steps and limitations. End with a checklist: repo public, Pages live, README complete, code runs from scratch.

OUTPUT FORMAT
For each step give: (a) a short explanation, (b) the full code or files, (c) the command to run it, (d) what I should see if it worked. Do steps 1-2 first, then wait for me to say "continue" before moving on.
""")
print("Type of response :", type(response).__name__)  # AIMessage
print("Answer           :", response.content)
print("Token usage      :", response.usage_metadata)

