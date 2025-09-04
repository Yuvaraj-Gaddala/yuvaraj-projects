import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

# Try to load sample dataset
data_path = Path("data/movies_sample.csv")
if not data_path.exists():
    raise FileNotFoundError("Dataset not found. Make sure data/movies_sample.csv exists or replace with your dataset.")

movies = pd.read_csv(data_path)

# Ensure required columns exist
required_cols = {"title", "genres"}
if not required_cols.issubset(movies.columns):
    raise ValueError(f"Dataset must contain columns: {required_cols}")

# Fill missing values in genres
movies['genres'] = movies['genres'].fillna('')

# Vectorize genres text
cv = CountVectorizer(stop_words='english')
count_matrix = cv.fit_transform(movies['genres'])

# Compute cosine similarity matrix
cosine_sim = cosine_similarity(count_matrix, count_matrix)

# Build index mapping
movies = movies.reset_index(drop=True)
indices = pd.Series(movies.index, index=movies['title']).drop_duplicates()

def recommend(title: str, n: int = 5):
    """Return a list of n recommended movie titles similar to the given title."""
    if title not in indices:
        return [f"'{title}' not found in database."]
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    # Sort by similarity score (descending), skip the first (the same movie)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]
    movie_indices = [i for i, _ in sim_scores]
    return movies['title'].iloc[movie_indices].tolist()

if __name__ == "__main__":
    sample_title = "Toy Story (1995)"
    print(f"Recommended movies for: {sample_title}")
    for m in recommend(sample_title, 5):
        print("-", m)
