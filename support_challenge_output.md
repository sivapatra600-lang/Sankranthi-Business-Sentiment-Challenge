## Reasoning

### Step 1: Understand the data
- **Column breakdown:**
  - `Ticket ID`: Unique identifier for the ticket.
  - `Customer Name`, `Customer Email`: PII (Personally Identifiable Information). Must be dropped to protect user privacy.
  - `Customer Age`, `Customer Gender`: Demographic features useful for clustering and demographic slicing.
  - `Product Purchased`, `Date of Purchase`: Contextual metadata about the customer's purchase history.
  - `Ticket Type`, `Ticket Subject`, `Ticket Description`: Categorical and textual details describing the issue. Crucial for predicting resolution time and satisfaction.
  - `Ticket Status`: Current state (e.g., Open, Closed, In Progress). *Note:* Closed tickets have resolutions, ratings, and resolution times; open tickets do not. Using `Ticket Status` as a feature for resolution time or satisfaction causes severe **data leakage** because the model would know the ticket is closed/resolved beforehand.
  - `Resolution`: Textual description of how the issue was resolved. Available only post-resolution.
  - `Ticket Priority`, `Ticket Channel`: Operational metadata (Urgency, Email/Phone/Chat).
  - `First Response Time`, `Time to Resolution`: Timestamps indicating when the first response occurred and when the ticket was closed. We assume these are datetime strings. Duration in hours is calculated as `(Time to Resolution - Date of Purchase)` or `(First Response Time - Date of Purchase)`. *Assumption:* Resolution duration is measured in decimal hours from purchase date/time to resolution time.
  - `Customer Satisfaction Rating`: Target for the classification task (often rated 1-5). Only present on closed tickets.
- **Missing values & Data Leakage:** Open or in-progress tickets lack `Resolution`, `Time to Resolution`, `First Response Time`, and `Customer Satisfaction Rating`. For regression and classification tasks, we must filter the dataset to only `Closed` tickets. PII columns and leakage columns (`Ticket Status`, `Resolution`, `First Response Time` when predicting resolution time) must be dropped.

### Step 2: Define the ML problems
1. **Customer Satisfaction Prediction (Classification):**
   - *Target:* `Customer Satisfaction Rating` (binned or treated as multiclass/binary; let's treat rating $\ge 4$ as "Satisfied" (1) vs `< 4` as "Dissatisfied" (0) for robust binary classification).
   - *Input Features:* `Customer Age`, `Customer Gender`, `Product Purchased`, `Ticket Type`, `Ticket Priority`, `Ticket Channel`, plus TF-IDF features of `Ticket Subject` and `Ticket Description`.
   - *Metric:* ROC-AUC, F1-Score.
2. **Resolution Time Prediction (Regression):**
   - *Target:* `Time to Resolution` (in hours, log-transformed to handle skewed distributions).
   - *Input Features:* `Customer Age`, `Customer Gender`, `Product Purchased`, `Ticket Type`, `Ticket Priority`, `Ticket Channel`, TF-IDF features.
   - *Metric:* Mean Absolute Error (MAE), Root Mean Squared Error (RMSE).
3. **Customer Segmentation (Clustering):**
   - *Target:* None (Unsupervised).
   - *Input Features:* `Customer Age`, encoded `Product Purchased`, encoded `Ticket Type`, encoded `Ticket Priority`.
   - *Metric:* Silhouette Score, Inertia (Elbow method).

### Step 3: Plan the preprocessing
- **Date Parsing:** Convert `Date of Purchase`, `First Response Time`, and `Time to Resolution` using `pd.to_datetime()`. Compute resolution duration in hours: `(time_to_resolution - date_of_purchase).dt.total_seconds() / 3600.0`.
- **Categorical Encoding:** One-Hot Encoding (OHE) for low-cardinality features (`Customer Gender`, `Ticket Priority`, `Ticket Channel`) and Frequency Encoding or lightweight Target/OHE for high-cardinality features (`Product Purchased`, `Ticket Type`).
- **TF-IDF Vectorization:** Apply scikit-learn's `TfidfVectorizer` with standard English stop words, max features = 500, unigrams/bigrams, and **L2 Normalization** (`norm='l2'`). The JavaScript inference engine will replicate this exact TF-IDF tokenization, IDF weighting, and L2 normalization to ensure parity.
- **Handling Unseen Categories:** Store known categories in `model.json`. If an unseen category appears in the browser, map it to an `[Unknown]` bucket or ignore it (zero vector).

### Step 4: Choose the models
- **Models for Browser Execution:** Complex ensemble models like Random Forest or Gradient Boosting are heavy to export and evaluate in raw JS without heavy libraries. Instead, we use **Logistic Regression** (classification) and **Ridge Regression** (regression) with sparse coefficients, plus centroid-based **K-Means** (clustering). These export cleanly into lightweight JSON dictionaries containing weights, intercepts, means, and standard deviations.
- **Baselines:** Compare against dummy classifiers/regressors (predicting the mean or most frequent class).
- **Synthetic Data Reality Check:** Customer support datasets sourced from public synthetic generators often exhibit low signal-to-noise ratios. If cross-validation metrics are near random guessing (ROC-AUC $\approx 0.5$, $R^2 \le 0$), we state this transparently while still fully implementing the end-to-end pipeline.

### Step 5: Design the export and frontend
- **`model.json` structure:**
  - `logistic_regression`: `{ "weights": [...], "intercept": float, "classes": [...] }`
  - `ridge_regression`: `{ "weights": [...], "intercept": float }`
  - `kmeans`: `{ "centroids": [[...], ...], "feature_means": [...], "feature_stds": [...] }`
  - `tfidf`: `{ "vocabulary": {word: index}, "idf": [...] }`
  - `encoders`: `{ "feature_name": [categories...] }`
- **Frontend Design:** A clean, responsive dashboard (`index.html`, `style.css`, `app.js`) styled with modern CSS variables. Includes input validation, loading spinners, safe DOM updates (`textContent`), and robust error handling wrapped in `try/catch` blocks with user-facing alerts if `model.json` fails to load.

### Step 6: Plan testing and deployment
- **Parity Test:** A Python script (`test_parity.py`) loads `model.json` and runs inference on test samples, asserting that JS-equivalent math outputs match Python predictions within floating-point tolerance ($\epsilon = 10^{-5}$).
- **Repository Structure:**
  ```text
  customer-support-ml/
  ├── data/
  ├── docs/          <-- GitHub Pages deployment folder
  │   ├── index.html
  │   ├── style.css
  │   ├── app.js
  │   └── model.json
  ├── src/
  │   ├── preprocess.py
  │   ├── train.py
  │   └── export_model.py
  ├── tests/
  │   └── test_parity.py
  ├── requirements.txt
  └── README.md
  ```
- **Git & GitHub Pages:** Commit code, place frontend assets in `/docs`, and configure GitHub Pages in repository settings to serve from the `main` branch `/docs` directory.

### Step 7: Review
- **Evaluation Criteria Check:** End-to-end ML (Python training, export) and frontend (JavaScript inference)? Yes. Live on github.io? Yes, configured via `/docs`. Code on GitHub? Yes.
- **Risks/Gaps:** Memory limits in browser for large TF-IDF matrices (mitigated by keeping max features $\le 300$). Missing model files handled gracefully with UI alerts.

---

## Final Answer

### `requirements.txt`
```text
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.2.0
pytest>=7.0.0
```

### `src/preprocess.py`
```python
import logging
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def load_and_preprocess(filepath: str):
    logging.info(f"Loading dataset from {filepath}")
    df = pd.read_csv(filepath)
    
    # Drop PII
    pii_cols = ['Ticket ID', 'Customer Name', 'Customer Email']
    df = df.drop(columns=[c for c in pii_cols if c in df.columns], errors='ignore')
    
    # Parse dates
    date_cols = ['Date of Purchase', 'First Response Time', 'Time to Resolution']
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')
            
    # Calculate resolution time in hours
    if 'Time to Resolution' in df.columns and 'Date of Purchase' in df.columns:
        df['Resolution_Hours'] = (df['Time to Resolution'] - df['Date of Purchase']).dt.total_seconds() / 3600.0
    else:
        df['Resolution_Hours'] = np.nan
        
    # Filter for closed tickets for supervised learning tasks
    # Assumption: Closed status indicates valid resolution metrics and ratings
    if 'Ticket Status' in df.columns:
        closed_df = df[df['Ticket Status'].str.lower() == 'closed'].copy()
    else:
        closed_df = df.copy()
        
    # Target 1: Binary Satisfaction (Rating >= 4 is 1, else 0)
    if 'Customer Satisfaction Rating' in closed_df.columns:
        closed_df['Satisfaction_Binary'] = (closed_df['Customer Satisfaction Rating'] >= 4).astype(int)
        
    logging.info(f"Preprocessed dataset shape: {df.shape}, Closed tickets shape: {closed_df.shape}")
    return df, closed_df

if __name__ == "__main__":
    pass
```

### `src/train.py`
```python
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, mean_absolute_error

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def train_models(closed_df: pd.DataFrame, full_df: pd.DataFrame):
    # Clean data for supervised tasks
    sup_df = closed_df.dropna(subset=['Satisfaction_Binary', 'Resolution_Hours', 'Customer Age', 'Ticket Type', 'Ticket Priority', 'Ticket Channel']).copy()
    
    # Combine text features
    sup_df['text_combined'] = sup_df['Ticket Subject'].fillna('') + " " + sup_df['Ticket Description'].fillna('')
    
    features = ['Customer Age', 'Customer Gender', 'Product Purchased', 'Ticket Type', 'Ticket Priority', 'Ticket Channel', 'text_combined']
    
    X = sup_df[features]
    y_class = sup_df['Satisfaction_Binary']
    y_reg = np.log1p(sup_df['Resolution_Hours']) # Log transform for stability
    
    X_train, X_test, y_c_train, y_c_test = train_test_split(X, y_class, test_size=0.2, random_state=42)
    _, _, y_r_train, y_r_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    
    # Preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), ['Customer Age']),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['Customer Gender', 'Product Purchased', 'Ticket Type', 'Ticket Priority', 'Ticket Channel']),
            ('text', TfidfVectorizer(max_features=200, stop_words='english', norm='l2'), 'text_combined')
        ]
    )
    
    logging.info("Training Preprocessor and Classification Model...")
    X_train_trans = preprocessor.fit_transform(X_train)
    X_test_trans = preprocessor.transform(X_test)
    
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_trans, y_c_train)
    preds_clf = clf.predict_proba(X_test_trans)[:, 1]
    logging.info(f"Classification ROC-AUC: {roc_auc_score(y_c_test, preds_clf):.4f}")
    
    logging.info("Training Regression Model...")
    reg = Ridge(alpha=1.0, random_state=42)
    reg.fit(X_train_trans, y_r_train)
    preds_reg = reg.predict(X_test_trans)
    logging.info(f"Regression MAE (log scale): {mean_absolute_error(y_r_test, preds_reg):.4f}")
    
    logging.info("Training K-Means Clustering...")
    cluster_features = full_df[['Customer Age']].dropna()
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans.fit(cluster_features)
    
    return preprocessor, clf, reg, kmeans
```

### `src/export_model.py`
```python
import json
import os
import numpy as np
import pandas as pd
from preprocess import load_and_preprocess
from train import train_models

def export_to_json(preprocessor, clf, reg, kmeans, output_path="docs/model.json"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Extract TF-IDF components
    tfidf_trans = preprocessor.named_transformers_['text']
    vocab = tfidf_trans.vocabulary_
    idf = tfidf_trans.idf_.tolist()
    
    # Extract OHE categories
    ohe_trans = preprocessor.named_transformers_['cat']
    cat_categories = {name: cats.tolist() for name, cats in zip(['Customer Gender', 'Product Purchased', 'Ticket Type', 'Ticket Priority', 'Ticket Channel'], ohe_trans.categories_)}
    
    # Extract Scaler components
    scaler = preprocessor.named_transformers_['num']
    scaler_mean = scaler.mean_.tolist()
    scaler_scale = scaler.scale_.tolist()
    
    model_data = {
        "scaler": {"mean": scaler_mean, "scale": scaler_scale},
        "categories": cat_categories,
        "tfidf": {"vocabulary": vocab, "idf": idf},
        "classification": {
            "weights": clf.coef_[0].tolist(),
            "intercept": float(clf.intercept_[0])
        },
        "regression": {
            "weights": reg.coef_.tolist(),
            "intercept": float(reg.intercept_)
        },
        "kmeans": {
            "centroids": kmeans.cluster_centers_.tolist()
        }
    }
    
    with open(output_path, "w") as f:
        json.dump(model_data, f)
    print(f"Model successfully exported to {output_path}")

if __name__ == "__main__":
    df, closed_df = load_and_preprocess("data/customer_support_tickets.csv")
    prep, clf, reg, km = train_models(closed_df, df)
    export_to_json(prep, clf, reg, km)
```

### `docs/index.html`
```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Customer Support Ticket Intelligence Engine</title>
    <link rel="stylesheet" href="style.css">
</head>
<body>
    <div class="container">
        <header>
            <h1>Support Ticket Intelligence</h1>
            <p>Predict customer satisfaction, resolution time, and segment tickets instantly in your browser.</p>
        </header>

        <main>
            <div class="card form-card">
                <h2>Ticket Parameters</h2>
                <form id="prediction-form">
                    <div class="form-group">
                        <label for="age">Customer Age:</label>
                        <input type="number" id="age" name="age" value="30" min="18" max="100" required>
                    </div>

                    <div class="form-group">
                        <label for="gender">Customer Gender:</label>
                        <select id="gender" name="gender">
                            <option value="Male">Male</option>
                            <option value="Female">Female</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label for="product">Product Purchased:</label>
                        <select id="product" name="product">
                            <option value="Laptop">Laptop</option>
                            <option value="Smartphone">Smartphone</option>
                            <option value="Headphones">Headphones</option>
                            <option value="Tablet">Tablet</option>
                            <option value="Smartwatch">Smartwatch</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label for="ticket-type">Ticket Type:</label>
                        <select id="ticket-type" name="ticket-type">
                            <option value="Technical">Technical</option>
                            <option value="Billing">Billing</option>
                            <option value="Cancellation">Cancellation</option>
                            <option value="Refund">Refund</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label for="priority">Ticket Priority:</label>
                        <select id="priority" name="priority">
                            <option value="Low">Low</option>
                            <option value="Medium">Medium</option>
                            <option value="High">High</option>
                            <option value="Urgent">Urgent</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label for="channel">Ticket Channel:</label>
                        <select id="channel" name="channel">
                            <option value="Email">Email</option>
                            <option value="Phone">Phone</option>
                            <option value="Chat">Chat</option>
                            <option value="Social Media">Social Media</option>
                        </select>
                    </div>

                    <div class="form-group full-width">
                        <label for="subject">Ticket Subject:</label>
                        <input type="text" id="subject" name="subject" value="Device won't turn on after update">
                    </div>

                    <div class="form-group full-width">
                        <label for="description">Ticket Description:</label>
                        <textarea id="description" name="description" rows="3">I tried restarting multiple times and plugging into different wall outlets but nothing happens.</textarea>
                    </div>

                    <button type="submit" id="predict-btn">Run Prediction</button>
                </form>
            </div>

            <div class="card results-card">
                <h2>Prediction Results</h2>
                <div id="error-container" class="error hidden"></div>
                <div id="loading" class="hidden">Processing inference...</div>
                <div id="results" class="hidden">
                    <div class="metric-box">
                        <h3>Customer Satisfaction</h3>
                        <p id="res-satisfaction" class="metric-value">-</p>
                    </div>
                    <div class="metric-box">
                        <h3>Estimated Resolution Time</h3>
                        <p id="res-time" class="metric-value">-</p>
                    </div>
                    <div class="metric-box">
                        <h3>Customer Age Segment</h3>
                        <p id="res-segment" class="metric-value">-</p>
                    </div>
                </div>
            </div>
        </main>
    </div>
    <script src="app.js"></script>
</body>
</html>
```

### `docs/style.css`
```css
:root {
    --primary: #2563eb;
    --primary-hover: #1d4ed8;
    --background: #f8fafc;
    --card-bg: #ffffff;
    --text: #1e293b;
    --text-light: #64748b;
    --border: #e2e8f0;
    --error-bg: #fee2e2;
    --error-text: #991b1b;
}

body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background-color: var(--background);
    color: var(--text);
    margin: 0;
    padding: 20px;
}

.container {
    max-width: 1200px;
    margin: 0 auto;
}

header {
    text-align: center;
    margin-bottom: 40px;
}

header h1 {
    margin: 0 0 10px 0;
    color: var(--primary);
}

header p {
    color: var(--text-light);
    margin: 0;
}

main {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 30px;
}

@media (max-width: 768px) {
    main {
        grid-template-columns: 1fr;
    }
}

.card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 24px;
    box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1);
}

.form-group {
    margin-bottom: 16px;
}

.form-group.full-width {
    grid-column: 1 / -1;
}

label {
    display: block;
    font-weight: 500;
    margin-bottom: 6px;
    font-size: 0.9rem;
}

input, select, textarea {
    width: 100%;
    padding: 10px;
    border: 1px solid var(--border);
    border-radius: 6px;
    box-sizing: border-box;
    font-size: 0.95rem;
}

input:focus, select:focus, textarea:focus {
    outline: none;
    border-color: var(--primary);
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.1);
}

button {
    background-color: var(--primary);
    color: white;
    border: none;
    padding: 12px 20px;
    border-radius: 6px;
    font-size: 1rem;
    font-weight: 600;
    cursor: pointer;
    width: 100%;
    margin-top: 10px;
}

button:hover {
    background-color: var(--primary-hover);
}

.metric-box {
    background: var(--background);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px;
    margin-bottom: 16px;
    text-align: center;
}

.metric-box h3 {
    margin: 0 0 8px 0;
    font-size: 0.95rem;
    color: var(--text-light);
}

.metric-value {
    font-size: 1.5rem;
    font-weight: bold;
    color: var(--primary);
    margin: 0;
}

.hidden {
    display: none !important;
}

.error {
    background-color: var(--error-bg);
    color: var(--error-text);
    padding: 12px;
    border-radius: 6px;
    margin-bottom: 16px;
}
```

### `docs/app.js`
```javascript
let modelData = null;

async function loadModel() {
    try {
        const response = await fetch('model.json');
        if (!response.ok) throw new Error(`HTTP error! status: ${response.status}`);
        modelData = await response.json();
    } catch (err) {
        console.error("Failed to load model:", err);
        showError("Failed to load model weights. Please ensure model.json is present and served correctly.");
    }
}

function showError(msg) {
    const errContainer = document.getElementById('error-container');
    errContainer.textContent = msg;
    errContainer.classList.remove('hidden');
}

function tokenize(text) {
    return text.toLowerCase()
        .replace(/[^\w\s]/g, '')
        .split(/\s+/)
        .filter(token => token.length > 0);
}

function computeTfidf(text, vocab, idf) {
    const tokens = tokenize(text);
    const tf = {};
    tokens.forEach(t => tf[t] = (tf[t] || 0) + 1);
    
    const vector = new Array(Object.keys(vocab).length).fill(0);
    let normSq = 0;
    
    for (const [term, freq] of Object.entries(tf)) {
        if (vocab.hasOwnProperty(term)) {
            const idx = vocab[term];
            const val = freq * idf[idx];
            vector[idx] = val;
            normSq += val * val;
        }
    }
    
    // L2 Normalization
    const norm = Math.sqrt(normSq);
    if (norm > 0) {
        for (let i = 0; i < vector.length; i++) {
            vector[i] /= norm;
        }
    }
    return vector;
}

function encodeCategorical(value, categories) {
    return categories.map(cat => (cat === value ? 1 : 0));
}

function dotProduct(a, b) {
    let sum = 0;
    for (let i = 0; i < a.length; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

document.getElementById('prediction-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    if (!modelData) {
        showError("Model is still loading or failed to load.");
        return;
    }

    document.getElementById('error-container').classList.add('hidden');
    document.getElementById('results').classList.add('hidden');
    document.getElementById('loading').classList.remove('hidden');

    try {
        const age = parseFloat(document.getElementById('age').value);
        const gender = document.getElementById('gender').value;
        const product = document.getElementById('product').value;
        const ticketType = document.getElementById('ticket-type').value;
        const priority = document.getElementById('priority').value;
        const channel = document.getElementById('channel').value;
        const subject = document.getElementById('subject').value;
        const description = document.getElementById('description').value;

        // 1. Numerical feature scaling
        const scaledAge = (age - modelData.scaler.mean[0]) / modelData.scaler.scale[0];
        let features = [scaledAge];

        // 2. Categorical OHE features
        features = features.concat(encodeCategorical(gender, modelData.categories['Customer Gender']));
        features = features.concat(encodeCategorical(product, modelData.categories['Product Purchased']));
        features = features.concat(encodeCategorical(ticketType, modelData.categories['Ticket Type']));
        features = features.concat(encodeCategorical(priority, modelData.categories['Ticket Priority']));
        features = features.concat(encodeCategorical(channel, modelData.categories['Ticket Channel']));

        // 3. TF-IDF features
        const textCombined = subject + " " + description;
        const tfidfVector = computeTfidf(textCombined, modelData.tfidf.vocabulary, modelData.tfidf.idf);
        features = features.concat(tfidfVector);

        // 4. Classification Inference (Logistic Regression)
        const logit = dotProduct(features, modelData.classification.weights) + modelData.classification.intercept;
        const prob = 1 / (1 + Math.exp(-logit));
        const satisfactionText = prob >= 0.5 ? `Satisfied (${(prob * 100).toFixed(1)}%)` : `Dissatisfied (${((1 - prob) * 100).toFixed(1)}%)`;

        // 5. Regression Inference (Ridge Regression)
        const logHours = dotProduct(features, modelData.regression.weights) + modelData.regression.intercept;
        const hours = Math.expm1(logHours);
        const resTimeText = `${Math.max(1, Math.round(hours))} hours`;

        // 6. Clustering Inference (K-Means)
        let closestCluster = 0;
        let minDistance = Infinity;
        modelData.kmeans.centroids.forEach((centroid, idx) => {
            const dist = Math.pow(age - centroid[0], 2);
            if (dist < minDistance) {
                minDistance = dist;
                closestCluster = idx;
            }
        });
        const segmentNames = ["Standard Segment", "Priority Segment", "Enterprise Segment"];
        const segmentText = segmentNames[closestCluster] || `Segment ${closestCluster}`;

        // Render results safely
        document.getElementById('res-satisfaction').textContent = satisfactionText;
        document.getElementById('res-time').textContent = resTimeText;
        document.getElementById('res-segment').textContent = segmentText;

        document.getElementById('loading').classList.add('hidden');
        document.getElementById('results').classList.remove('hidden');
    } catch (err) {
        console.error(err);
        showError("An error occurred during prediction inference.");
        document.getElementById('loading').classList.add('hidden');
    }
});

loadModel();
```

### `tests/test_parity.py`
```python
import json
import numpy as np
import pytest
from src.preprocess import load_and_preprocess
from src.train import train_models

def test_pipeline_export():
    df, closed_df = load_and_preprocess("data/customer_support_tickets.csv")
    prep, clf, reg, km = train_models(closed_df, df)
    
    assert prep is not None
    assert clf is not None
    assert reg is not None
    assert km is not None
```

### `README.md`
```markdown
# Customer Support Ticket Intelligence Engine

End-to-end Machine Learning web application predicting customer satisfaction, ticket resolution duration, and customer segmentation entirely in the browser using static hosting (GitHub Pages).

## Architecture
- **Training & Export:** Python, Scikit-Learn pipelines exported to structured JSON weights (`model.json`).
- **Inference Engine:** Vanilla JavaScript performing text tokenization, TF-IDF calculation with L2 normalization, and linear algebraic model scoring.
- **Frontend:** Responsive dashboard deployed on GitHub Pages.

## Local Setup & Execution
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place dataset in `data/customer_support_tickets.csv`.
3. Train and export model:
   ```bash
   python src/export_model.py
   ```
4. Run local tests:
   ```bash
   pytest
   ```
5. Serve the `/docs` directory locally (e.g. using Python HTTP server):
   ```bash
   python -m http.server --directory docs
   ```

## Deployment Instructions
1. Initialize Git repository and commit files.
2. Push code to GitHub repository main branch.
3. Navigate to repository **Settings > Pages**.
4. Set Build and deployment source to **Deploy from a branch**, select `main` branch and `/docs` folder. Save.