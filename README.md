# 🎬 CineMatch AI
A content-based movie recommendation engine that suggests movies based on selected genres — powered by TF-IDF, SVD, and K-Nearest Neighbors, served through FastAPI.

## 🚀 Key Features
*   **Genre-Based Recommendations:** Select one or more genres and get instantly matched movie suggestions.
*   **TF-IDF Weighted Matching:** Rare, distinctive genres are weighted higher than common ones for more meaningful recommendations.
*   **Paginated Results:** Browse through multiple pages of recommendations (6 at a time) using Next/Previous controls.
*   **Cinema-Themed UI:** A marquee-style interface with ticket-stub genre selectors and animated movie cards.

## 📁 Repository Structure
*   **`main.py`** — FastAPI backend containing the `/recommend` route and model inference logic.
*   **`train.py`** — Training script that builds the TF-IDF vectorizer, SVD compression, and KNN model.
*   **`genre_utils.py`** — Shared tokenizer/preprocessor functions used by both training and inference.
*   **`models/`** — Saved model artifacts (`model_knn.pkl`, `data.pkl`, `mlb.pkl`, `svd.pkl`).
*   **`templates/index.html`** — Responsive frontend UI with genre selection and paginated results.

## 🛠️ Setup & Local Deployment
### Prerequisites
*   Python 3.8+ installed.
*   pip package manager.

### Installation
```bash
git clone https://github.com/bawa-mj/ml-movie-recommendation-engine.git
cd ml-movie-recommendation-engine
pip install fastapi uvicorn pandas numpy scikit-learn joblib python-multipart
python train.py
uvicorn main:app --reload --port 8001
```
Open `http://127.0.0.1:8001` in your browser.

## 📸 Application Preview
### 🎛️ Genre Selection & Recommendations
![CineMatch AI UI](https://github.com/bawa-mj/ml-movie-recommendation-engine/blob/main/ml-movie-recommendation-engine-ss.png)


