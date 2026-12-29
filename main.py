from src.clustering import ( 
    build_feature_matrix, 
    clustering_preparation, 
    create_tfidf_matrix,
    prepare_books_text, 
    find_best_k, 
    k_plot, 
    describe_clusters, 
    cluster_books) 
from src.data_selection.data_loader import DataLoader
from src.data_selection.data_cleaner import clean_data
from src.analysis.reviews_analysis import calculate_weighted_score_reviews
from src.data_selection.language_filter import filter_english
from src.analysis.run_sentiment_pipeline import run_sentiment_pipeline
from src.save_and_read_results import save_results
from src.recomendation import recommend_books


def main():
    try:
        loader = DataLoader()
        reviews_df, books_df = loader.prepare_data()
        reviews_df, books_df = filter_english(reviews_df, books_df)
        reviews_df, books_df = clean_data(reviews_df, books_df) # lemmatize=False - tutaj chyba lepiej False
        save_results(reviews_df, "pkl", "cleaned_reviews")
        save_results(books_df, "pkl", "cleaned_books")


        weighted_scores = calculate_weighted_score_reviews(reviews_df, books_df) # top books
        # saving for future
        save_results(weighted_scores, "csv", "weighted_scores")


        books_sentiment = run_sentiment_pipeline(reviews_df, books_df, sample_size=50000, min_reviews_per_book=5, batch_size=10000) 
        # zapis w pliku sentymentów

        books_analysis = clustering_preparation(books_df, weighted_scores, books_sentiment)
        books_analysis = prepare_books_text(books_analysis)
        save_results(books_analysis, "pkl", "books_analysis") #pkl,  bo tu mamy kolumny z listami 


        tfidf_matrix, vectorizer = create_tfidf_matrix(books_analysis)
        X = build_feature_matrix(tfidf_matrix, books_analysis)

        example_chosen_k = 30

        k_results = find_best_k(X, range(10, 101, 10))# ręczny dobór tego by sprawdzić optymalne k
        save_results(k_results, "csv", "k_results")
        k_plot(k_results["k"], k_results["inertia"], k_results["silhouette_score"])

        books_clustered, kmeans_model = cluster_books(X, books_analysis, example_chosen_k)
        save_results(books_clustered, "pkl", "books_clustered")


        summary_cluster_analysis = describe_clusters(books_clustered,tfidf_matrix, vectorizer)
        save_results(summary_cluster_analysis, "csv", "cluster_summary")

        # recommendation
        sample_title = books_clustered["title"].iloc[0]
        recs = recommend_books(sample_title,books_clustered, X)
        save_results(recs, "csv", "recommendations")        


    except (FileNotFoundError, ValueError, RuntimeError, OSError) as e:
        print(f"Wystąpił błąd podczas przetwarzania  danych: {e}")
        return
    else:
        print("Przygotowanie danych zakończono pomyślnie")
        print("Recenzje (po czyszczeniu): ", reviews_df.shape)
        print("Książki (po czyszczeniu): ", books_df.shape)
        print(books_df.head())
        print(reviews_df.head())
        print(weighted_scores.head()) # top books
        print(books_sentiment.head())
        print("X:", X.shape)
        print(k_results)
        print(summary_cluster_analysis.to_string(index=False))
    
    


if __name__ == "__main__":
    main()
