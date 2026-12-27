"""Wykrywanie języka recenzji i opisów. Do uruchomienia raz:

python -m src.language_filter

Wyniki trafiają do data/ i są potem tylko wczytywane przez filter_english().
"""

import os
import pandas as pd
from lingua import Language, LanguageDetectorBuilder

REVIEWS_LANG = os.path.join("data", "reviews_language.csv")
BOOKS_LANG = os.path.join("data", "books_language.csv")

detector = LanguageDetectorBuilder.from_all_languages().build()


def is_english(text):
    """Sprawdza, czy tekst jest w języku angielskim."""

    if not isinstance(text, str) or len(text.strip()) < 20:
        return True

    language = detector.detect_language_of(text[:400])

    return language == Language.ENGLISH


def save_languages(reviews_df, books_df):
    """Sprawdza język i zapisuje True/False dla każdego wiersza."""
    for texts, path in [
        (books_df["description"], BOOKS_LANG),
        (reviews_df["review/text"], REVIEWS_LANG),
    ]:
        mask = texts.map(is_english)
        mask.to_frame("is_english").to_csv(path, index=False)
        print(f"{path}: nieanglojęzyczne {(~mask).sum()} z {len(mask)}")


def filter_english(reviews_df, books_df):
    """Zamienia nieangielskie recenzje i opisy na braki (null)."""

    reviews_df, books_df = reviews_df.copy(), books_df.copy()

    reviews_mask = pd.read_csv(REVIEWS_LANG)["is_english"].to_numpy()
    books_mask = pd.read_csv(BOOKS_LANG)["is_english"].to_numpy()

    # where: True -> tekst zostaje, False -> null
    reviews_df["review/text"] = reviews_df["review/text"].where(reviews_mask)
    books_df["description"] = books_df["description"].where(books_mask)

    return reviews_df, books_df


if __name__ == "__main__":
    from src.data_selection.data_loader import DataLoader
    reviews_df, books_df = DataLoader().prepare_data()
    save_languages(reviews_df, books_df)
