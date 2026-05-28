import pandas as pd
import joblib as jb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
#import csv datasets
df_credit = pd.read_csv('data/tmdb_5000_credits.csv')
df_movies = pd.read_csv('data/tmdb_5000_movies.csv')

sampleData = df_movies.sample(4800, random_state=42)
#columns of the movies dataset
"""
['budget', 'genres', 'homepage', 'id', 'keywords',
'original_language', 'original_title', 'overview', 
'popularity', 'production_companies', 'production_countries',
'release_date', 'revenue', 'runtime', 'spoken_languages',
'status', 'tagline', 'title', 'vote_average', 'vote_count']
"""

vectorizer = TfidfVectorizer(stop_words='english', max_features=10000) #saveddd
tfidf_matrix = vectorizer.fit_transform(sampleData['overview'].fillna(''))
vocab = vectorizer.get_feature_names_out()
matrix_df = pd.DataFrame(tfidf_matrix.toarray(), columns=vocab)

similarity_matrix = cosine_similarity(tfidf_matrix) #saved 
similarity_df = pd.DataFrame(similarity_matrix, index=sampleData['title'], columns=sampleData['title'])

jb.dump(vectorizer, 'models/tfidf_vectorizer.pkl')
jb.dump(similarity_df, 'models/similarity_df.pkl')


# target_movie = 'The Dark Knight'
# similar_movies = similarity_df[target_movie].sort_values(ascending=False)
# top5_similar_movies = similar_movies[1:6]
# print(f"Top 5 movies similar to '{target_movie}':")
# for movie, similarity in top5_similar_movies.items():
#     print(f"{movie} (Similarity: {similarity:.4f})")