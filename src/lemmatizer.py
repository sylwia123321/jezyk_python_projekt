"""Lematyzacja recenzji. Do uruchomienia raz:

python -m src.lemmatizer

Wyniki trafiają partiami do data/lemmas/. Po przerwaniu wystarczy uruchomić
ponownie: gotowe partie są pomijane. Po zmianie danych lub czyszczenia tekstu
trzeba usunąć folder data/lemmas/ i policzyć lematy od nowa.
"""

import os
import time
from glob import glob

import pandas as pd

LEMMAS_DIR = os.path.join("data", "lemmas")


def lemmatize_texts(texts, n_process=4, batch_size=500):
    """Zamienia słowa na formy podstawowe, np. running -> run. Zachowuje indeks."""

    import spacy

    try:
        nlp = spacy.load(
            "en_core_web_sm", disable=["parser", "ner"]
        )  # wczytanie modelu
    except OSError as e:
        raise RuntimeError(
            "Brak modelu spaCy. Wykonaj w terminalu: "
            "python -m spacy download en_core_web_sm"
        ) from e

    docs = nlp.pipe(texts.astype(str), batch_size=batch_size, n_process=n_process)

    lemmas = []
    for doc in docs:  # każda recenzja
        slowa = []
        for t in doc:  # każde słowo w recenzji
            if not t.is_punct and not t.is_space:  # pomiń kropki, przecinki, spacje
                slowa.append(t.lemma_.lower())  # forma podstawowa, małymi literami
        lemmas.append(" ".join(slowa))  # sklej słowa w jeden tekst

    return pd.Series(lemmas, index=texts.index, name="review_lemma")


def save_lemmas(texts, part_size=20_000, n_process=4):
    """Lematyzuje teksty partiami i zapisuje każdą partię do osobnego pliku."""

    os.makedirs(LEMMAS_DIR, exist_ok=True)
    starts = range(0, len(texts), part_size)

    for number, start in enumerate(starts, 1):
        path = os.path.join(LEMMAS_DIR, f"part_{start:07d}.pkl")
        if os.path.isfile(path):
            print(f"Partia {number}/{len(starts)}: gotowa")
            continue

        begin = time.time()
        lemmas = lemmatize_texts(texts.iloc[start : start + part_size], n_process)

        # najpierw plik tymczasowy żeby przerwanie nie zostawiło uciętej partii
        lemmas.to_pickle(path + ".tmp")
        os.replace(path + ".tmp", path)
        print(f"Partia {number}/{len(starts)}: {(time.time() - begin) / 60:.1f} min")


def add_lemmas(reviews_df):
    """Dołącza zapisane lematy po numerze wiersza z reviews.csv (indeksie)."""

    paths = sorted(glob(os.path.join(LEMMAS_DIR, "part_*.pkl")))
    if not paths:
        raise FileNotFoundError(
            "Brak lematów w data/lemmas/. Pobierz je z Dysku Google "
            "albo uruchom: python -m src.lemmatizer"
        )

    lemmas = pd.concat([pd.read_pickle(path) for path in paths])
    reviews_df = reviews_df.assign(review_lemma=lemmas.reindex(reviews_df.index))

    missing = reviews_df["review_lemma"].isna().sum()
    if missing:
        raise ValueError(
            f"Brak lematów dla {missing} recenzji. Dokończ: python -m src.lemmatizer"
        )
    return reviews_df


if __name__ == "__main__":
    from src.data_cleaner import clean_reviews
    from src.data_loader import DataLoader
    from src.language_filter import filter_english

    reviews_df, books_df = DataLoader().prepare_data()
    reviews_df, books_df = filter_english(reviews_df, books_df)
    reviews_df = clean_reviews(reviews_df, lemmatize=False)
    save_lemmas(reviews_df["review_text"])
