"""Lematyzacja recenzji.

Gotowe lematy pobierają się same z Dysku Google przy lemmatize=True.
Żeby policzyć je od nowa (po zmianie danych lub czyszczenia tekstu),
trzeba usunąć folder data/lemmas/ i uruchomić: python -m src.lemmatizer
"""

import os
import time
from glob import glob
import tarfile
import pandas as pd
import spacy
import gdown

LEMMAS_DIR = os.path.join("data", "lemmas")
LEMMAS_FILE_ID = "1xHz-q6WYMFc51dsSasFhTW-9P6DrM71d"


def lemmatize_texts(texts, n_process=4, batch_size=500):
    """Zamienia słowa na formy podstawowe, np. running -> run. Zachowuje indeks."""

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


def download_lemmas():
    """Pobiera gotowe lematy z Dysku Google i rozpakowuje do data/lemmas/."""

    archive = "lemmas.tar.gz"
    print("Pobieranie lematów z Dysku Google...")
    try:
        gdown.download(id=LEMMAS_FILE_ID, output=archive)
        with tarfile.open(archive) as tar:
            tar.extractall(".", filter="data")
    except Exception as e:
        raise RuntimeError(
            "Nie udało się pobrać lematów. Pobierz je ręcznie "
            "albo uruchom: python -m src.lemmatizer"
        ) from e
    os.remove(archive)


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

    pattern = os.path.join(LEMMAS_DIR, "part_*.pkl")
    if not glob(pattern):  # brak lematów lokalnie na dysku -> pobierz z Dysku Google
        download_lemmas()

    paths = sorted(glob(pattern))
    if not paths:
        raise FileNotFoundError(
            "Paczka z Dysku nie zawiera plików data/lemmas/part_*.pkl"
        )

    lemmas = pd.concat([pd.read_pickle(path) for path in paths])
    reviews_df = reviews_df.assign(review_lemma=lemmas.reindex(reviews_df.index))

    missing = reviews_df["review_lemma"].isna().sum()
    if missing:
        raise ValueError(
            f"Brak lematów dla {missing} recenzji. Usuń data/lemmas/ i uruchom: "
            "python -m src.lemmatizer"
        )
    return reviews_df


if __name__ == "__main__":
    from src.data_selection.data_cleaner import clean_reviews
    from src.data_selection.data_loader import DataLoader
    from src.data_selection.language_filter import filter_english
    reviews_df, books_df = DataLoader().prepare_data()
    reviews_df, books_df = filter_english(reviews_df, books_df)
    reviews_df = clean_reviews(reviews_df, lemmatize=False)
    save_lemmas(reviews_df["review_text"])
