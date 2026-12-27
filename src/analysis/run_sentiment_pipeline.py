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
    model_qualities_display,
)

from src.save_and_read_results import save_results


 # lemmatize jednak dałabym False domyslnie póki co tutaj 
def run_sentiment_pipeline(reviews_clean, books_clean, sample_size=50000, min_reviews_per_book=5, batch_size=10000, text_col="review_text"):
    if text_col not in reviews_clean.columns:
        raise ValueError(
            f"Brak kolumny '{text_col}' w reviews_clean. Dostępne: {list(reviews_clean.columns)}"
        )

    if sample_size is not None and len(reviews_clean) > sample_size:
        train_df = reviews_clean.sample(n=sample_size, random_state=42)
    else:
        train_df = reviews_clean

    train_input = train_df.assign(review_text=train_df[text_col])

    model, _, X_test, _, y_test = model_training_pipeline(
        train_input, test_size=0.2, random_state=42
    )

    y_pred = model.predict(X_test)
    report_str = classification_report(
        y_test, y_pred, target_names=["negative", "positive"]
    )

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    top_pos, top_neg = top_words_impact(model, n=20)

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    model_path = save_sentiment_model(model, out_dir / "sentiment_model.pkl")

    scored_batches = [
        predict_reviews_sentiment(batch, model, text_col=text_col)
        for batch in iter_review_batches(reviews_clean, batch_size=batch_size)
    ]
    if scored_batches:
        scored_reviews = pd.concat(scored_batches, ignore_index=True)
    else:
        scored_reviews = reviews_clean.copy()
        scored_reviews["sentiment_pred"] = pd.Series(dtype="int64")

    books_sentiment = aggregate_sentiment_by_book(
        scored_reviews, key_col="book_id", min_reviews=min_reviews_per_book
    )

    if "book_id" in books_clean.columns:
        books_sentiment = books_sentiment.merge(
            books_clean[["book_id", "title", "authors", "categories"]].drop_duplicates(
                "book_id"
            ),
            on="book_id",
            how="left",
        )

    report_txt = (
        f"Train sample size: {len(train_df)}\n"
        f"Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}\n\n"
        f"{report_str}\n"
        "TOP POSITIVE:\n" + top_pos.to_string(index=False) + "\n\n"
        "TOP NEGATIVE:\n" + top_neg.to_string(index=False) + "\n"
    )
    report_df, conf_matr = model_qualities_display(X_test, y_test, model)
    try:
        save_results(books_sentiment, "csv", "books_sentiment")
        save_results(report_txt,"txt", "sentiments_report")
        save_results(report_df, "csv", "sentiments_metrics")
        save_results(conf_matr, "pdf", "confusion_matrix")   
        save_results(top_pos, "csv", "top_positive_words")
        save_results(top_neg, "csv", "top_negative_words")      
            
    except RuntimeError as exc:
        raise RuntimeError(f"Błąd zapisu wyników do katalogu '{out_dir}'.") from exc

    print(f"Zapisano model: {model_path}")
    print(f"Zapisano sentyment książek:  ({len(books_sentiment)} wierszy)")
    print(f"Zapisano raport")
    return books_sentiment 

