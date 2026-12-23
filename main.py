from src.data_loader import DataLoader
from src.data_cleaner import clean_data
from src.analysis.reviews_analysis import calculate_weighted_score_reviews
from src.language_filter import filter_english


def main():
    try:
        loader = DataLoader()
        reviews_df, books_df = loader.prepare_data()

        # wymaga wcześniejszego uruchomienia: python -m src.language_filter
        reviews_df, books_df = filter_english(reviews_df, books_df)

        reviews_df, books_df = clean_data(
            reviews_df, books_df, lemmatize=False
        )  # lemmatize = True działa na razie bardzo wolno. Będę próbować ją zoptymalizować + trzeba będzie sprawdzić, czy wpływa pozytywnie na jakość analizy sentymentu.
        top_books = calculate_weighted_score_reviews(reviews_df, books_df)

    except (FileNotFoundError, ValueError, RuntimeError, OSError) as e:
        print(f"Wystąpił błąd podczas przetwarzania  danych: {e}")
        return
    else:
        print("Przygotowanie danych zakończono pomyślnie")
        print("Recenzje (po czyszczeniu): ", reviews_df.shape)
        print("Książki (po czyszczeniu): ", books_df.shape)
        print(books_df.head())
        print(reviews_df.head())
        print(top_books.head())


if __name__ == "__main__":
    main()
