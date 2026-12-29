from sklearn.metrics.pairwise import cosine_similarity


def recommend_books(title, books_clustered, X, n=5):
   """Funkcja do rekomendacji książek na bazie podobieństwa cosinusowego"""
   books_clustered = books_clustered.reset_index(drop=True)
   if len(books_clustered) != X.shape[0]:
      raise ValueError("Liczba wierszy w tabeli i macierzy cech nie jest jednakowa!")
   book_position = find_book_position(title, books_clustered)
   cluster_id = books_clustered.loc[book_position, "cluster"]# bo mamy true, w reset_index, więc możemy tak zrobić
   mask = (books_clustered["cluster"] == cluster_id)
   candidate_positions = books_clustered.index[mask]
   candidate_positions = candidate_positions[candidate_positions != book_position]# filtrowanie
   if candidate_positions.empty:
      candidate_positions = books_clustered.index[books_clustered.index != book_position]
   cos_sim = cosine_similarity(X[[book_position]], X[candidate_positions]).ravel()
   order = (-cos_sim).argsort()[:n]
   top_positions = candidate_positions.to_numpy()[order]
   top_scores = cos_sim[order]
   recomendations = books_clustered.iloc[top_positions].copy()
   recomendations["similarity"] = top_scores
   cols = [c for c in ["title", "authors", "cluster", "similarity"] if c in recomendations.columns]
   return recomendations[cols].reset_index(drop = True)




def find_book_position(title, books_clustered):
   """Funkcja na znalezienie pozycji książki."""
   title_key = title.casefold().strip()
   all_titles = books_clustered["title"].str.casefold().str.strip()
   matches = books_clustered.index[all_titles == title_key]
   if len(matches) == 0:
      raise ValueError(f"Nie znaleziono książki o tytule '{title}'.")
   return matches[0]