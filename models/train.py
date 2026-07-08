import pandas as pd
import joblib
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import TruncatedSVD
from genre_utils import genre_tokenizer, genre_preprocessor

# ------------------------------------------------------------------
# Pathing setup
# ------------------------------------------------------------------
base_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_dir, '..', 'data', 'movies.csv')

df = pd.read_csv(data_path)

# ------------------------------------------------------------------
# FILTER: 2016 and above
# ------------------------------------------------------------------
df['year'] = df['title'].str.extract(r'\((\d{4})\)$')
df['year'] = pd.to_numeric(df['year'], errors='coerce')
df = df.dropna(subset=['year', 'genres'])
df = df[df['year'] >= 2016].copy()
df = df.reset_index(drop=True)
print(f"Training on {len(df)} modern movies.")

if len(df) < 10:
    raise ValueError("Not enough movies after filtering (need at least 10). "
                      "Check your dataset or lower the year threshold.")

# ------------------------------------------------------------------
# PREPROCESSING — TF-IDF instead of plain binary encoding
# ------------------------------------------------------------------
# Plain MultiLabelBinarizer treats every genre as equally important.
# TF-IDF instead down-weights common genres (Drama, Comedy) and
# up-weights rarer, more distinctive genres (Film-Noir, War, Musical),
# which produces noticeably more meaningful "nearest neighbor" results.

df['genre_list'] = df['genres'].str.split('|')

tfidf = TfidfVectorizer(
    tokenizer=genre_tokenizer,
    preprocessor=genre_preprocessor,
    token_pattern=None
)
genre_matrix = tfidf.fit_transform(df['genre_list'])
print(f"Vocabulary (unique genres) size: {len(tfidf.vocabulary_)}")

# ------------------------------------------------------------------
# DYNAMIC SVD — choose components based on explained variance,
# instead of a hardcoded 50
# ------------------------------------------------------------------
n_features = genre_matrix.shape[1]
max_components = min(50, n_features - 1, len(df) - 1)

# Fit a probe SVD with max possible components to inspect variance curve
probe = TruncatedSVD(n_components=max_components, random_state=42)
probe.fit(genre_matrix)

cumulative_variance = np.cumsum(probe.explained_variance_ratio_)
# Pick the smallest number of components that explains >= 95% of variance,
# falling back to max_components if 95% is never reached (common with
# small/sparse genre vocabularies).
target_variance = 0.95
n_components = int(np.searchsorted(cumulative_variance, target_variance) + 1)
n_components = min(n_components, max_components)

print(f"Features detected: {n_features}. "
      f"Selected {n_components} SVD components "
      f"(explains {cumulative_variance[n_components-1]*100:.1f}% of variance).")

svd = TruncatedSVD(n_components=n_components, random_state=42)
compressed_matrix = svd.fit_transform(genre_matrix)

# ------------------------------------------------------------------
# TRAIN KNN
# ------------------------------------------------------------------
n_neighbors = min(6, len(df))
model_knn = NearestNeighbors(metric='cosine', algorithm='brute', n_neighbors=n_neighbors)
model_knn.fit(compressed_matrix)

# ------------------------------------------------------------------
# EVALUATION — Jaccard similarity of recommended genres vs query genres
# (a practical "accuracy" proxy for a content-based recommender,
# since there are no ground-truth labels to compute classification
# accuracy against)
# ------------------------------------------------------------------
def jaccard(set_a, set_b):
    set_a, set_b = set(set_a), set(set_b)
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)

sample_size = min(200, len(df))
sample_indices = np.random.RandomState(42).choice(len(df), size=sample_size, replace=False)

scores = []
for idx in sample_indices:
    distances, indices = model_knn.kneighbors(
        compressed_matrix[idx].reshape(1, -1), n_neighbors=n_neighbors
    )
    query_genres = df.iloc[idx]['genre_list']
    neighbor_indices = [i for i in indices[0] if i != idx]
    if not neighbor_indices:
        continue
    neighbor_scores = [
        jaccard(query_genres, df.iloc[n]['genre_list']) for n in neighbor_indices
    ]
    scores.append(np.mean(neighbor_scores))

avg_similarity = np.mean(scores) if scores else 0.0
print(f"\nEvaluation — Average genre similarity of recommendations: "
      f"{avg_similarity*100:.1f}%")
print("(Higher is better — this measures how well the recommended movies' "
      "genres match the input movie's genres, averaged over a random sample.)")

# ------------------------------------------------------------------
# SAVE
# ------------------------------------------------------------------
joblib.dump(model_knn, os.path.join(base_dir, 'model_knn.pkl'))
joblib.dump(df, os.path.join(base_dir, 'data.pkl'))
joblib.dump(tfidf, os.path.join(base_dir, 'mlb.pkl'))  # kept filename for compatibility with main.py
joblib.dump(svd, os.path.join(base_dir, 'svd.pkl'))
joblib.dump(compressed_matrix, os.path.join(base_dir, 'compressed_matrix.pkl'))

print("\nTraining complete successfully!")