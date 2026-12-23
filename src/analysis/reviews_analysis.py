# Krok 4: Srednia recenzji
def calculate_weighted_score_reviews(reviews_df, books_df):
    global_mean = reviews_df["review_score"].mean()
    trust_level = 20
    # normalization + weighting:
    # do stringu -> lower letter-> usuwanie znakow bialych

    average_score = reviews_df.groupby("book_id")[
        "review_score"
    ].mean()  # zwykła średnia globalna
    average_amount = reviews_df.groupby("book_id")[
        "review_score"
    ].count()  # liczba recenzji dla danej książki
    # WR - Bayesian Weighted Rating equation
    weighted_score = (average_amount * average_score + trust_level * global_mean) / (
        average_amount + trust_level
    )

    weighted_score = weighted_score.sort_values(ascending=False)
    return (
        weighted_score.rename("weighted_score")
        .reset_index()
        .merge(books_df[["book_id", "title"]], on="book_id", how="left")
    )
