from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
import joblib
import os
from genre_utils import genre_tokenizer, genre_preprocessor  # noqa: F401 (needed to unpickle tfidf)

app = FastAPI()
templates = Jinja2Templates(directory="templates")

base_dir = os.path.dirname(os.path.abspath(__file__))
model_knn = joblib.load(os.path.join(base_dir, 'models', 'model_knn.pkl'))
df = joblib.load(os.path.join(base_dir, 'models', 'data.pkl'))
tfidf = joblib.load(os.path.join(base_dir, 'models', 'mlb.pkl'))  # filename kept as mlb.pkl for compatibility
svd = joblib.load(os.path.join(base_dir, 'models', 'svd.pkl'))


@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/recommend")
async def recommend(genres: list[str] = Form(...)):
    # tfidf.transform expects an iterable of tokenized genre lists,
    # matching the format used during training (e.g. [['Action', 'Sci-Fi']])
    user_vec = tfidf.transform([genres])
    user_vec_compressed = svd.transform(user_vec)

    # Fetch more than one page's worth so the frontend can page through
    # results (6 per page) without making a new request each time.
    n_neighbors = min(24, len(df))
    distances, indices = model_knn.kneighbors(user_vec_compressed, n_neighbors=n_neighbors)

    titles = df.iloc[indices[0]]['title'].tolist()
    return {"recommendations": titles}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)