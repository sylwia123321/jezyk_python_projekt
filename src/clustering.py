import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import numpy as np
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from src.save_and_read_results import save_results
import matplotlib.pyplot as plt



def clustering_preparation(books_df, weighted_scores, books_sentiment):
    """Łączy dane książek z wynikami analizy recenzji i sentymentu, przygotowując je do dalszej analizy klastrowania."""
    weighted = weighted_scores[["book_id", "weighted_score"]]
    sentiment = books_sentiment[["book_id", "avg_proba_pos", "reviews_count"]]
    return pd.merge(books_df, weighted, on="book_id", how="inner").merge(sentiment, on="book_id", how="inner")


def to_tokens(values):
    """Konwertuje listę wartości na pojedynczy string tokenów, zastępując znaki niealfanumeryczne podkreśleniami."""
    return " ".join(re.sub(r"\W+", "_", v.strip()) for v in values)


def prepare_books_text(books_analysis):
    """Tworzy kolumnę 'text' w DataFrame, łącząc opis książki, kategorie i autorów w jeden string do analizy tekstowej."""
    books_analysis = books_analysis.copy()
    books_analysis["text"] = (
        books_analysis["description"]
        + " "
        + books_analysis["categories"].map(to_tokens)
        + " "
        + books_analysis["authors"].map(to_tokens)
    )
    return books_analysis   

def create_tfidf_matrix(books_analysis):
    """Tworzy macierz TF-IDF na podstawie kolumny 'text' w DataFrame książek."""
    vectorizer = TfidfVectorizer(
        max_features=20000,
        stop_words="english", 
        min_df=5,
        max_df=0.8,
        sublinear_tf=True)
    tfidf_matrix = vectorizer.fit_transform(books_analysis["text"])
    return tfidf_matrix, vectorizer

def build_feature_matrix(tfidf_matrix, books_analysis):
    """Tworzy macierz cech do klastrowania, łącząc zredukowaną macierz TF-IDF z danymi liczbowymi."""
    svd_and_reduced = TruncatedSVD(n_components=100, random_state=42).fit_transform(tfidf_matrix) # zredukowane svd z fit_transform 
    normalized = Normalizer(copy=False).fit_transform(svd_and_reduced) # tekstowa część danych, znormalizowana
    standardized = StandardScaler().fit_transform(books_analysis[["weighted_score", "avg_proba_pos"]])*0.3 # liczby - przykładowa waga, możemy nie przywiązywać się do niej
    return np.hstack([normalized, standardized])

def find_best_k(X, k_values):
    """Funkcja do znalezienia najlepszego k dla klastrowania."""
    results = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
        km.fit(X)
        inertia = km.inertia_ # do obliczenia sumy kwadratów odległości punktów od centroidów
        score = silhouette_score(X, km.labels_, sample_size=5000, random_state=42) # do oceny jakości klastrowania, im wyższy tym lepiej
        results.append((k, inertia, score))
    return pd.DataFrame(results, columns=["k", "inertia", "silhouette_score"])


def k_plot(k,inertia, silhouette):
    """Wykres k(inertia)"""
    fig, (ax1, ax2) = plt.subplots(1,2,figsize=(12,4))
    ax1.plot(k, inertia,marker = "o")
    ax1.set_title("Inertia vs k")
    ax1.set_xlabel("k")
    ax1.set_ylabel("inertia")
    ax1.grid(True)

    ax2.plot(k, silhouette, marker="o")
    ax2.set_title("Silhouette score vs k")
    ax2.set_xlabel("k")
    ax2.set_ylabel("silhouette_score")
    ax2.grid(True)
    fig.tight_layout()
    save_results(fig, "pdf", "statystyka_k")
    
    
def cluster_books(X, books_analysis, k):
    """Podział na klastry za pomocą K-Means, zwraca kopię tabeli oraz model"""
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X)
    books_clustered = books_analysis.copy()
    books_clustered["cluster"] = labels
    return books_clustered, model


def describe_clusters(books_clustered, tfidf_matrix, vectorizer, top_n=10):
    """Opisuje każdy klaster: rozmiar, kategorie, słowa, przykładowe tytuły, średnie."""
    feature_names = vectorizer.get_feature_names_out()
    rows = []
    for cluster in sorted(books_clustered["cluster"].unique()):
        mask = (books_clustered["cluster"] == cluster).to_numpy()#true/false tablica do wycięcia wierszy z tfidf_matrix
        members = books_clustered[mask]

        tfidf_vector = tfidf_matrix[mask].mean(axis=0)
        tfidf_vector_update = np.asarray(tfidf_vector).ravel()
        top_idx = (-tfidf_vector_update).argsort()[:top_n]# by zaczynało się od największej wagi
        top_terms = ", ".join(feature_names[top_idx])


        top_categories = (members["categories"].explode().value_counts(normalize=True).head(3))
        top_categories = ", ".join(f"{name} ({share:.0%})" for name, share in top_categories.items())
        
        example_titles = "; ".join(members["title"].sample(min(3, len(members)), random_state=42) )
        
        avg_proba_pos = members["avg_proba_pos"].mean()
        avg_weighted_score = members["weighted_score"].mean()
       
        results = {
            "cluster": cluster,
                "size": len(members),
                "top_categories": top_categories,
                "top_terms": top_terms,
                "example_titles": example_titles,
                "avg_weighted_score": avg_weighted_score,
                "avg_proba_pos": avg_proba_pos,
        }

        rows.append(results)
    return pd.DataFrame(rows)


#def recomendation 