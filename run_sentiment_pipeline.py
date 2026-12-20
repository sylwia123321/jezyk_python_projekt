from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.analysis.sentiment_analysis import (
aggregate_sentiment_by_book,
iter_review_batches,
model_training_pipeline,
predict_reviews_sentiment,
save_sentiment_model,
top_words_impact,
)
from src.data_cleaner import clean_data
from src.data_loader import DataLoader

def main(sample_size=50000, min_reviews_per_book=5, batch_size=10000):
    loader = DataLoader()
    reviews_df, books_df = loader.prepare_data()
    reviews_clean, books_clean = clean_data(reviews_df, books_df, lemmatize=False)
    if sample_size is not None and len(reviews_clean) > sample_size:
        train_df = reviews_clean.sample(n=sample_size, random_state=42)
    else:
        train_df = reviews_clean

    model, _, X_test, _, y_test = model_training_pipeline(
        train_df, test_size=0.2, random_state=42
    )

    y_pred = model.predict(X_test)
    report_str= classification_report(
        y_test, y_pred, target_names=["negative", "positive"]
    )

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    top_pos, top_neg = top_words_impact(model, n=20)

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    model_path = save_sentiment_model(model, out_dir / "sentiment_model.pkl")

    scored_batches = [
        predict_reviews_sentiment(batch, model)
        for batch in iter_review_batches(reviews_clean, batch_size=batch_size)
    ]
    if scored_batches:
        scored_reviews = pd.concat(scored_batches, ignore_index=True)
    else:
        scored_reviews = reviews_clean.copy()
        scored_reviews["sentiment_pred"] = pd.Series(dtype="int64")

    books_sentiment = aggregate_sentiment_by_book(
        scored_reviews, key_col="title_key", min_reviews=min_reviews_per_book
    )

    if "title_key" in books_clean.columns:
        books_sentiment = books_sentiment.merge(
            books_clean[["title_key", "title", "authors", "categories"]].drop_duplicates("title_key"),
            on="title_key",
            how="left",
        )

    books_sentiment_path = out_dir / "books_sentiment.csv"

    report_path = out_dir / "sentiment_report.txt"

    try:
        books_sentiment.to_csv(books_sentiment_path, index=False)

        with report_path.open("w", encoding="utf-8") as f:
            f.write(f"Train sample size: {len(train_df)}\n")
            f.write(f"Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}\n\n")
            f.write(report_str + "\n")
            f.write("TOP POSITIVE:\n" + top_pos.to_string(index=False) + "\n\n")
            f.write("TOP NEGATIVE:\n" + top_neg.to_string(index=False) + "\n")
    except OSError as exc:
        raise RuntimeError(
            f"Błąd zapisu wyników do katalogu '{out_dir}'."
        ) from exc

    print(f"Zapisano model: {model_path}")
    print(f"Zapisano sentyment książek: {books_sentiment_path} ({len(books_sentiment)} wierszy)")
    print(f"Zapisano raport: {report_path}")

if __name__ == "__main__":
    main(sample_size=50000, min_reviews_per_book=5, batch_size=10000)
