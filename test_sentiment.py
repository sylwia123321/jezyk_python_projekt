from src.analysis.sentiment_analysis import (
model_qualities_display,
model_training_pipeline,
top_words_impact,
)
from src.data_cleaner import clean_data
from src.data_loader import DataLoader
from pathlib import Path

def main():
    loader = DataLoader()
    reviews_df, books_df = loader.prepare_data()
    reviews_df, _ = clean_data(reviews_df, books_df, lemmatize=False)

    sample_size = min(50000, len(reviews_df))
    reviews_sample = reviews_df.sample(sample_size, random_state=42)

    model, _, X_test, _, y_test = model_training_pipeline(
        reviews_sample, test_size=0.2, random_state=42
    )

    model_qualities_display(X_test, y_test, model)
    top_pos, top_neg = top_words_impact(model, n=15)

    # Podgląd błędnych predykcji
    y_pred = model.predict(X_test)
    errors = X_test[y_test != y_pred]
    true_err = y_test[y_test != y_pred]
    pred_err = y_pred[y_test != y_pred]

    print("\nPrzykładowe pomyłki:")
    for text, t, p in list(zip(errors, true_err, pred_err))[:5]:
        snippet = str(text)[:140].replace("\n", " ")
        print(f" prawda={t} (1=poz, 0=neg) | pred={p} | {snippet}")

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    report_path = out_dir / "sentiment_baseline.txt"
    with report_path.open("w", encoding="utf-8") as f:
        f.write("TOP POSITIVE:\n")
        f.write(top_pos.to_string(index=False) + "\n\n")
        f.write("TOP NEGATIVE:\n")
        f.write(top_neg.to_string(index=False) + "\n\n")
    print(f"\nZapisano listę cech do: {report_path}")

if __name__ == "__main__":
    main()