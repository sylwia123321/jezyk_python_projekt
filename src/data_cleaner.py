import html
import spacy
import ast
import re
import string

# Krok 2: Czyszczenie danych
# - Reviews & books


def clean_data(reviews_df, books_df, lemmatize=False, nlp=None):
    """Czyści dane recenzji i książek."""

    reviews_df = clean_reviews(reviews_df, lemmatize, nlp)  # Czyszczenie tabeli Reviews
    books_df = clean_books(books_df)  # Czyszczenie tabeli Books
    reviews_df, books_df = add_book_id(reviews_df, books_df)  # Wspólny klucz
    reviews_df, books_df = order_columns(reviews_df, books_df)  # Kolejność kolumn

    return reviews_df, books_df


def order_columns(reviews_df, books_df):
    """Ustawia kolejność kolumn."""

    review_columns = ["book_id", "title", "review_score", "review_text", "review_clean"]
    if "review_lemma" in reviews_df.columns:  # jest tylko przy lemmatize=True
        review_columns.append("review_lemma")

    book_columns = ["book_id", "title", "authors", "categories", "description"]

    return reviews_df[review_columns], books_df[book_columns]


def add_book_id(reviews_df, books_df):
    """Nadaje książkom book_id, przenosi go do recenzji i normalizuje tytuły."""

    # usunięcie książek bez recenzji (loader dopasował je mimo innego zapisu tytułu)
    books_df = books_df[books_df["title"].isin(reviews_df["title"])]

    books_df = books_df.reset_index(drop=True)
    books_df["book_id"] = books_df.index

    reviews_df = reviews_df.merge(
        books_df[["title", "book_id"]], on="title", how="left", validate="many_to_one"
    )
    reviews_df["book_id"] = reviews_df["book_id"].astype("Int64")

    books_df["title"] = books_df["title"].map(normalize_title)

    return reviews_df, books_df


def normalize_title(title):
    """Ujednolica zapis tytułu, np. "DUNE " -> "Dune"."""

    title = string.capwords(title)
    return re.sub(
        r"\b(?:Ii|Iii|Iv|Vi|Vii|Viii|Ix|Xi|Xii)\b", lambda m: m.group().upper(), title
    )


def clean_reviews(reviews_df, lemmatize, nlp):
    """Czyści dane recenzji, usuwa brakujące wartości i przygotowuje tekst."""

    reviews_df = reviews_df.drop_duplicates()
    reviews_df.columns = reviews_df.columns.str.lower().str.replace("/", "_")

    reviews_df = reviews_df[["id", "title", "review_score", "review_text"]].dropna()
    if reviews_df.empty:
        raise ValueError("Brak dostępnych danych recenzji po oczyszczeniu.")

    reviews_df = reviews_df.copy()
    # ISBN-10/ASIN: tekst, zawsze 10 znaków
    reviews_df["id"] = reviews_df["id"].astype("string").str.zfill(10)

    reviews_df["review_score"] = reviews_df["review_score"].astype(int)

    reviews_df = preprocess_reviews_text(reviews_df, lemmatize, nlp)

    return reviews_df


def clean_books(books_df):
    """Czyści dane książek, usuwa brakujące wartości i puste listy."""

    books_df = books_df.copy()
    books_df.columns = books_df.columns.str.lower()

    books_df = books_df[["title", "authors", "categories", "description"]]

    # brak opisu jest dozwolony dlatego nie ma go w subset
    books_df = books_df.dropna(subset=["title", "authors", "categories"])
    books_df["description"] = books_df["description"].fillna("")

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

    books_df = books_df.drop_duplicates(subset="title")
    books_df = books_df.reset_index(drop=True)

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
    """Tworzy dwie wersje tekstu recenzji.

    review_text  - do sentymentu: bez HTML i adresów URL, z interpunkcją i emotkami
    review_clean - małe litery, bez interpunkcji
    """

    review_df = review_df.copy()

    if "review_text" not in review_df.columns:
        raise ValueError("Brak kolumny review_text")

    review_df["review_text"] = (
        review_df["review_text"]
        .astype("string")
        .map(html.unescape)  # zamiana html na zwykłe znaki, np. &amp -> &
        .str.replace(r"</?[a-zA-Z][^>]*>", " ", regex=True)  # znaczniki html
        .str.replace(
            r"https?://\S+|www\.\S+", " ", regex=True
        )  # usuwanie adresów stron internetowych
        .str.replace(r"[\u2018\u2019\u00b4`]", "'", regex=True)  # don’t -> don't
        .map(def_emotki)
        .map(shorten_repetitions)
        .str.replace(r"\s+", " ", regex=True)  # zamiana wielu spacji na jedną
        .str.strip()
    )

    review_df["review_clean"] = (
        review_df["review_text"]
        .str.lower()
        .str.replace(r"[^\w\s']", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    review_df = review_df[review_df["review_clean"].ne("")]

    return review_df


def lematize_review_text(review_df, nlp):
    """Wykonuje lematyzację słów w recenzjach ze pomocą spaCy."""

    review_df = review_df.copy()

    if "review_clean" not in review_df.columns:
        raise ValueError("Brak kolumny review_clean")

    review_df = review_df.copy()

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


def def_emotki(text):
    # Używać na review_text, bo w review_clean emotek już nie ma
    # Lista popularnych pozytywnych i negatywnych emotek
    positive_emotions = r"[:;=]-?(?:[)\]]+|[DPp](?!\w))"
    negative_emotions = r"[:=]'?-?[(\[]+(?!\w)|\b[Tt]_[Tt]\b"
    other_emotions = r"[:=]-?(?:[/\\|](?![\w/])|[oO](?!\w))"
    text = re.sub(
        positive_emotions, " happy_emotka ", text
    )  # Zamiana pozytywnych emotek
    text = re.sub(
        negative_emotions, " smutna_emotka ", text
    )  # Zamiana negatywnych emotek
    text = re.sub(other_emotions, " emotka_neutralna ", text)  # Zamiana innych emotek
    # Normalizacja białych znaków po podstawieniach
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def shorten_repetitions(text):
    # Zastępuje np. "suuuuper" na "super"
    text = re.sub(r"([a-z])\1{2,}", r"\1\1", text)
    return text.strip()


def english_only(text):
    # Usuwa wszystkie znaki niebędące literami angielskimi, cyframi lub podstawową interpunkcją
    text = re.sub(r'[^a-zA-Z0-9\s.,!?\'"_-]', "", text)
    return text.strip()
