import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def score_to_sentiment(score):
    """Przekształca ocenę na sentyment: 1-2 -> 0 (negatywna), 4-5 -> 1 (pozytywna), 3-> -1 (neutralna)."""
    if pd.isna(score):
        return -1
    score_num = pd.to_numeric(score, errors="coerce")
    if pd.isna(score_num):
        return -1
    if score_num >= 4:
        return 1
    if score_num <= 2:
        return 0
    return -1


def prepare_sentiment_text(reviews_df):
    """Tworzy etykiety sentymentu na podstawie review_score i usuwa recenzje neutralne/niekompletne."""
    required = {"review_text", "review_score"}
    missing = required - set(reviews_df.columns)
    if missing:
        raise ValueError(f"Brak wymaganych kolumn w reviews_df: {sorted(missing)}")

    df = reviews_df[["review_text", "review_score"]].dropna().copy()
    df["review_text"] = df["review_text"].astype(str).str.strip()
    df = df[df["review_text"].ne("")]
    df["Sentiment"] = df["review_score"].apply(score_to_sentiment)
    df = df[df["Sentiment"] != -1].reset_index(drop=True)
    df = df.drop_duplicates(subset="review_text").reset_index(drop=True)
    return df


def model_training_pipeline(reviews_df, test_size=0.2, random_state=42):
    """Buduje i trenuje pipeline TF-IDF + LogisticRegression."""
    ml_pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=5,
                    max_df=0.8,
                    sublinear_tf=True,
                    token_pattern=r"\b\w+\b",
                ),
            ),
            (
                "model",
                LogisticRegression(class_weight="balanced", max_iter=1000),
            ),
        ]
    )
    X_train, X_test, y_train, y_test = train_sentiment_model(
        reviews_df,
        test_size=test_size,
        random_state=random_state,
        ml_pipeline=ml_pipeline,
    )
    return ml_pipeline, X_train, X_test, y_train, y_test


def train_sentiment_model(reviews_df, test_size=0.2, random_state=42, ml_pipeline=None):
    """Dzieli dane i trenuje przekazany pipeline."""
    if ml_pipeline is None:
        raise ValueError("Brakuje ml_pipeline.")

    df = prepare_sentiment_text(reviews_df)
    if df["Sentiment"].nunique() < 2:
        raise ValueError("Za mało klas w danych do treningu klasyfikatora")

    X = df["review_text"]
    y = df["Sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    ml_pipeline.fit(X_train, y_train)
    return X_train, X_test, y_train, y_test


def model_qualities_display(X_test, y_test, model):
    """Wyświetla metryki oraz macierz pomyłek dla wytrenowanego pipeline'u."""
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=["negative", "positive"]))

    cm = confusion_matrix(y_test, y_pred)
    print("Macierz pomyłek:\n", cm)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"Accuracy: {accuracy:.4f} | Macro F1: {macro_f1:.4f}")

    ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["negative", "positive"]
    ).plot()
    plt.title("Macierz pomyłek")
    plt.tight_layout()
    plt.show()


def top_words_impact(model, n=20):
    """Zwraca i wyświetla n najważniejszych cech (słów/bigramów) dla klasy pozytywnej i negatywnej."""
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["model"]

    feature_names = vectorizer.get_feature_names_out()
    weights = classifier.coef_[0]

    top_pos_idx = weights.argsort()[-n:][::-1]
    top_neg_idx = weights.argsort()[:n]

    top_positive = pd.DataFrame(
        {"cecha": feature_names[top_pos_idx], "waga": weights[top_pos_idx]}
    )
    top_negative = pd.DataFrame(
        {"cecha": feature_names[top_neg_idx], "waga": weights[top_neg_idx]}
    )

    print(f"\nTop {n} cech -> pozytywna")
    print(top_positive.to_string(index=False))

    print(f"\nTop {n} cech -> negatywna")
    print(top_negative.to_string(index=False))

    return top_positive, top_negative


def save_sentiment_model(model, path="outputs/sentiment_model.pkl"):
    """Zapisuje wytrenowany pipeline sentymentu do pliku."""
    out_path = Path(path)
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            pickle.dump(model, f)
    except (OSError, pickle.PickleError) as exc:
        raise RuntimeError(f"Nie udało się zapisać modelu do '{out_path}'.") from exc
    return out_path


def load_sentiment_model(path="outputs/sentiment_model.pkl"):
    """Wczytuje zapisany pipeline sentymentu."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku modelu: '{in_path}'.")
    try:
        with in_path.open("rb") as f:
            return pickle.load(f)
    except (OSError, pickle.PickleError, EOFError, AttributeError) as exc:
        raise RuntimeError(f"Nie udało się wczytać modelu z '{in_path}'.") from exc


def iter_review_batches(reviews_df, batch_size=10000):
    """Generator zwracający kolejne partie recenzji jako Dataframe"""
    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size <= 0
    ):
        raise ValueError("Parametr batch_size musi być liczbą całkowitą większą od 0.")

    for start in range(0, len(reviews_df), batch_size):
        yield reviews_df.iloc[start : start + batch_size].copy()


def predict_reviews_sentiment(reviews_df, model, text_col="review_text"):
    """Dodaje do kopii reviews_df predykcję klasy (0/1) i prawdopodobieństwo pozytywu"""
    if text_col not in reviews_df.columns:
        raise ValueError(f"Brak kolumny {text_col} w reviews_df.")

    out = reviews_df.copy()
    texts = out[text_col].astype(str)

    try:
        out["sentiment_pred"] = model.predict(texts)
        if hasattr(model, "predict_proba"):
            out["sentiment_proba_pos"] = model.predict_proba(texts)[:, 1]
    except ValueError as exc:
        raise RuntimeError(
            f"Nie udało się policzyć predykcji dla kolumny '{text_col}'."
        ) from exc

    return out


def aggregate_sentiment_by_book(scored_reviews_df, key_col="book_id", min_reviews=5):
    """Agreguje sentyment recenzji do poziomu książki."""

    if (
        not isinstance(min_reviews, int)
        or isinstance(min_reviews, bool)
        or min_reviews <= 0
    ):
        raise ValueError("Parametr min_reviews musi być liczbą większą od 0")

    required = {key_col, "sentiment_pred"}
    missing = required - set(scored_reviews_df.columns)
    if missing:
        raise ValueError(f"Brak wymaganych kolumn: {sorted(missing)}")

    agg_dict = {
        "reviews_count": ("sentiment_pred", "count"),
        "positive_share": ("sentiment_pred", "mean"),
    }
    if "sentiment_proba_pos" in scored_reviews_df.columns:
        agg_dict["avg_proba_pos"] = ("sentiment_proba_pos", "mean")
    if "review_score" in scored_reviews_df.columns:
        agg_dict["avg_rating"] = ("review_score", "mean")

    grouped = scored_reviews_df.groupby(key_col, as_index=False).agg(**agg_dict)
    grouped = grouped[grouped["reviews_count"] >= min_reviews].copy()
    sort_col = (
        "avg_proba_pos" if "avg_proba_pos" in grouped.columns else "positive_share"
    )

    return grouped.sort_values(
        [sort_col, "reviews_count"], ascending=[False, False]
    ).reset_index(drop=True)
