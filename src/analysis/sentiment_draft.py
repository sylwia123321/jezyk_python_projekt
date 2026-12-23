# Tu na razie są pomysły tylko

import data_loader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.feature_extraction.text import TfidfVectorizer

#### pipeline creation
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn import LogisticRegression


def score_to_sentiment(score):
    """Przekształca ocenę na sentyment. 1-2: Negative, 3: Neutral, 4-5: Positive"""
    if score >= 4:
        return 1 #'Positive'
    elif score <= 2:
        return 0 #'Negative'
    else:
        return -1 #'Neutral' 


def prepare_sentiment_text(reviews_df):
    """Tworzenie etykiet sentymentu na podstawie review_score"""
    df = reviews_df[["review_text", "review_score"]].copy()
    df['Sentiment'] = df['review_score'].apply(score_to_sentiment)
    df = df[df['Sentiment'] != -1]  # Usuwanie recenzji neutralnych dla train poki co
    return df


def model_training_pipeline(reviews_df, test_size=0.2, random_state=42):
    """Pipeline do trenowania modelu klasyfikacji sentymentu"""
    ml_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True, max_df=0.8, token_pattern=r'\b\w+\b')),
    ('model', LogisticRegression(class_weight='balanced', max_iter=1000)),
    ])
    X_train, X_test, y_train, y_test = train_sentiment_model(reviews_df, test_size=test_size, random_state=random_state, ml_pipeline=ml_pipeline)
    return ml_pipeline, X_train, X_test, y_train, y_test

def train_sentiment_model(reviews_df, test_size=0.2, random_state=42, ml_pipeline=None):
    """Uczy model klasyfikacji sentymentu"""
    if ml_pipeline is None:
        raise ValueError("ml_pipeline must be provided for training the sentiment model.")
    df = prepare_sentiment_text(reviews_df)
    x = df['review_text']
    y = df['Sentiment']
    X_train, X_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=y
    )
    ml_pipeline.fit(X_train, y_train)
    return X_train, X_test, y_train, y_test 


def model_qualities_display(X_test, y_test, model):
    """Wyświetla metryki modelu klasyfikacji sentymentu"""
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=["negatywna", "pozytywna"]))
    cm = confusion_matrix(y_test, y_pred)
    print("Macierz pomyłek:\n", cm)
    accuracy = accuracy_score(y_true= y_test, y_pred=y_pred)
    # DZIEWCZYNY: czy potrzebujemy f1 do sentymentow?
    #f1 makro bo mamy dwie klasy, by policzyć średnią F1 dla każdej, zwrocić średnią arytmetyczną
    f1 = f1_score(y_true=y_test, y_pred=y_pred, average='macro')
    print(f"Accuracy to: {accuracy:.2f},  a F1: {f1:.2f}")
    ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["negatywna", "pozytywna"]
    ).plot()
    plt.title("Macierz pomyłek")
    plt.show()



def top_words_impact(model, n =20):
    """Wyświetla wpływ najważniejszych słów na klasyfikację sentymentu, wyznaczenie tych słow najważniejszych"""
    pass 

# Poki co - brak pomysłow na kolejne funkcje