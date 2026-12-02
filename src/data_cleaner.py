import html
import spacy
import ast
import re
from lingua import Language, LanguageDetectorBuilder

# Krok 2: Czyszczenie danych
# - Reviews & books


def clean_data(reviews_df, books_df, lemmatize=False, nlp=None):
    """Czyści dane recenzji i książek."""

    reviews_df = clean_reviews(reviews_df, lemmatize, nlp)  # Czyszczenie tabeli Reviews
    books_df = clean_books(books_df)  # Czyszczenie tabeli Books

    return reviews_df, books_df


def clean_reviews(reviews_df, lemmatize, nlp):
    """Czyści dane recenzji, usuwa brakujące wartości i przygotowuje tekst."""

    reviews_df = reviews_df.copy()
    reviews_df.columns = reviews_df.columns.str.lower()

    reviews_df.rename(
        columns={"review/text": "review_text", "review/score": "review_score"},
        inplace=True,
    )
    reviews_df = reviews_df.drop_duplicates()
    reviews_df = reviews_df[["id", "title", "review_score", "review_text"]].dropna()
    if reviews_df.empty:
        raise ValueError("Brak dostępnych danych recenzji po oczyszczeniu.")

    reviews_df = preprocess_reviews_text(reviews_df, lemmatize, nlp)

    return reviews_df


def clean_books(books_df):
    """Czyści dane książek, usuwa brakujące wartości i puste listy."""

    books_df = books_df.copy()
    books_df.columns = books_df.columns.str.lower()

    selected_book_columns = ["title", "authors", "categories", "description"]
    existing_book_columns = [
        column for column in selected_book_columns if column in books_df.columns
    ]

    books_df = books_df[existing_book_columns].dropna()  # wyrzucenie samych NaNów

    for column in ["authors", "categories"]:
        if column in books_df.columns:
            books_df[column] = books_df[column].apply(parse_list)

            books_df[column] = books_df[column].apply(
                lambda values: [
                    value.lower().strip()
                    for value in values
                    if isinstance(value, str) and value.strip()
                ]
            )

    books_df["title_key"] = (
        books_df["title"].astype(str).str.lower().str.strip()
    )  # kolumna do łaczenia danych z reviews

    # books_df = books_df.drop_duplicates(subset="title_key")

    books_df = books_df.reset_index(drop=True)  # spójne indeksy

    if books_df.empty:
        raise ValueError("Brak dostępnych danych książek po oczyszczeniu.")

    return books_df


def parse_list(value):
    """Zamienia tekstową reprezentację listy na listę Pythona"""

    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        result = ast.literal_eval(value)
        return result if isinstance(result, list) else []
    except (ValueError, SyntaxError):
        return []


def preprocess_reviews_text(reviews_df, lemmatize, nlp):
    """Przygotowuje tekst recenzji i opcjonalnie wykonuje lematyzację."""

    reviews_df = clean_review_text(reviews_df)

    if lemmatize:
        if nlp is None:
            try:
                nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
            except OSError:
                raise RuntimeError(
                    "Brak modelu spaCy. Wykonaj w terminalu: "
                    "python -m spacy download en_core_web_sm"
                )
        reviews_df = lematize_review_text(reviews_df, nlp)

    return reviews_df


def clean_review_text(review_df):
    """Czyści tekst recenzji ze zbędnych znaków, nadmiarowych spacji, adresów URL i elementów HTML."""

    review_df = review_df.copy()

    if "review_text" not in review_df.columns:
        raise ValueError("Brak kolumny review_text")

    review_df["review_text"] = (
        review_df["review_text"]
        .astype("string")
        .apply(html.unescape)  # zamiana html na zwykłe znaki, np. &amp -> &
        .str.replace(r"<[^>]+>", " ", regex=True)  # usuwanie znaczników html
        .str.replace(
            r"https?://\S+|www\.\S+", " ", regex=True
        )  # usuwanie adresów stron internetowych
        .str.lower()
        # PYTANIE DO DZIEWCZYN: czy nie usunąć jeszcze tu '!' i '?' ?    !!!!!!!!!!!!!!!!!!!!!!!!
        .str.replace(
            r"[^\w\s']", " ", regex=True
        )  # usuwanie znaków specjalnych i interpunkcyjnych (zostają litery, cyfry, spacje i apostrofy)
        .str.replace(r"\s+", " ", regex=True)  # zamiana wielu spacji na jedną
        .str.strip()
    )

    review_df = review_df[review_df["review_text"].ne("")]

    return review_df


def lematize_review_text(review_df, nlp):
    """Wykonuje lematyzację słów w recenzjach ze pomocą spaCy."""

    review_df = review_df.copy()

    if "review_text" not in review_df.columns:
        raise ValueError("Brak kolumny review_text")

    # przetwarzanie partiami
    processed_reviews = nlp.pipe(review_df["review_text"], batch_size=2000)

    # zamiana słów na formy podstawowe, np. running -> run
    review_df["review_lemma"] = [
        " ".join(
            token.lemma_
            for token in processed_review
            if not token.is_punct and not token.is_space
        )
        for processed_review in processed_reviews
    ]

    return review_df


#!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
def def_emotki(text):
    # Lista popularnych pozytywnych i negatywnych emotek
    positive_emotions = r"[:;=](?:\s*-?)[)\]DP]|:P|:p"
    negative_emotions = r"[:;=](?:\s*-?)[(\[/{|]t_t"
    other_emotions = r"[:;=](?:\s*-?)[O/\\]|:O|:/|:\|"
    text = re.sub(positive_emotions, "happy_emotka", text)  # Zamiana pozytywnych emotek
    text = re.sub(
        negative_emotions, "smutna_emotka", text
    )  # Zamiana negatywnych emotek
    text = re.sub(other_emotions, "emotka_neutralna", text)  # Zamiana innych emotek
    # Normalizacja białych znaków po podstawieniach
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def shorten_repetitions(text):
    # Zastępuje np. "suuuuper" na "super"
    text = re.sub(r"([a-z])\1{2,}", r"\1", text, flags=re.IGNORECASE)
    return text.strip()


detector = LanguageDetectorBuilder.from_all_languages().build()


def is_english(text):
    """Sprawdza, czy tekst jest w języku angielskim."""

    if not isinstance(text, str) or len(text.strip()) < 20:
        return False

    language = detector.detect_language_of(text)

    return language == Language.ENGLISH


def check_english(df, column):
    """Sprawdza język tekstów i wyświetla informacje o nieanglojęzycznych rekordach."""

    mask = df[column].map(is_english)
    non_english_df = df.loc[~mask].copy()

    print(f"Liczba wszystkich rekordów: {len(df)}")
    print(f"Liczba tekstów nieanglojęzycznych: {len(non_english_df)}")

    print(non_english_df[column].head(50))

    return non_english_df


def remove_non_english(df, column):
    """Usuwa rekordy, których tekst nie jest w języku angielskim."""
    mask = df[column].map(is_english)
    cleaned_df = df.loc[mask].copy()

    print(f"Liczba rekordów przed usunięciem: {len(df)}")
    print(f"Liczba usuniętych rekordów: {(~mask).sum()}")
    print(f"Liczba rekordów po usunięciu: {len(cleaned_df)}")

    return cleaned_df
