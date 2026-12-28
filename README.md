# jezyk_python_projekt



**Wybrany temat projektu:** Analiza recenzji książek oraz ich rekomendacja.

_Autorzy:_
- Sylwia Wójs
- Gabriela Oracz
- Liliia Nakonechna


**Miejsce pierwszych pomysłów (bałagan twórczy):** https://colab.research.google.com/drive/1x4MpsCJqCmkBeYS00JPCn4BTG3FLKiiM?usp=sharing

**Opis projektu:** Analiza recenzji książek (odfiltrowano wyłącznie w języku angielskim) z Kaggle różnych gatunków. Liczenie sentymentu i statystyk, klastrowanie tytułów (K-Means na cechach TF-IDF i metrykach) oraz rekomendacje wewnątrz klastra.

**Cel projektu:** Zbadać recenzje, policzyć statystyki oraz podzielić książki na klastry. Rekomendacja książek w ramach wybranego klastra na podstawie cosine similarity.

**Źródło i opis wykorzystanych danych, rzeczy najważniejsze.**

W projekcie wykorzystano zbiór danych [Amazon Books Reviews](https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews) , zawierający informacje o książkach dostępnych na platformie Amazon oraz recenzje wystawione przez użytkowników.

Dane zostały podzielone na dwa zbiory:

- zbiór danych o książkach (`books_df`) - zawiera informacje dotyczące książek, takie jak tytuły, autorzy, kategorie oraz opisy.
-zbiór danych o recenzjach (`reviews_df`) - obejmuje informacje o ocenach przyznanych książkom oraz treści recenzji zamieszczonych przez użytkowników.

**Więcej szczegółów: [Eksploracyjna analiza danych](https://github.com/sylwia123321/jezyk_python_projekt/blob/main/AmazonBooksEDA.ipynb)**



**Najważniejsze funkcjonalności:**

1. Wczytanie danych (`DataLoader`): pobranie danych z Kaggle, ograniczając ich liczbę.

2. Filtrowanie języka (language_filter): wykrywanie języka angielskiego oraz zamiana tekstów nieangielskich na braki. 

3. Czyszczenie danych: usuwanie html i adresów url, zamiana emotek na tokeny, skracanie powtórzeń liter, usuwanie braków i duplikatów.

4. Dodanie lematyzacji: Gabriela dodaj tu czym to jest, proszę .*L

5. Ważona ocena książek: wykorzystanie wzoru: Bayesian weighted rating :

WR = (v*R+m*G/(v+m)),

gdzie: v - liczba recenzji książek; R - jej średnia ocena, G - średnia globalna, a m = 20 - poziom ufności (wybrany przykładowo).

6. Analiza sentymentu:  klasyfikator (TF-IDF + regresja logistyczna) uczony na ocenach, które są przekształceniami sentumentów. Dodano również metryki ewaluacji: macierz pomyłek, accuracy, F1, słowa o największym wpływie na sentyment oraz średni sentyment każdej książki.

7. Klasteryzacja : TF-IDF z opisu, kategorii i autorów, redukcja SVD do 100 wymiarów, dołączenie ocen i sentymentu, wybór k (inertia i silhouette), K-Means i podział na klastry.

8. Rekomendacje: Przy pomocy podobieństwa cosinusowego dobranie książek najbardziej podobnych do wybranych w odrębie klastra.
UZUEŁNIĆ LILIIA W JAKI SPOSÓB!!!!!!!!!!!!!!!!!!!!!!!!

9. Zapis wyników w różnych formatach oraz odczyt potrzebnych z nich (`save_results`, `load_results`)


Wykorzystane biblioteki (sposób instalacji - poprzez importy i pip install):

- pandas;

- numpy;

- sklearn;

- matplotlib.pyplot;

- pathlib;

- os;

- time;

- glob;

- tarfile;

- spacy;

- gdown;

- lingua;

- kagglehub;

- html;

- ast;

- re;

- string;

- pickle;


- moduły samych funckji z plików.



**Uruchomienie projektu:**
Instalacja odpowiednich bibliotek, jednorazowe wykrycie języków recenzji, uruchomienie pliku main oraz odpowiednich komórek w Colabie. Ostatecznie: przetestowanie w pytest. Wyniki projektu zapisane są w folderze: _results_.


**Struktura:**



Projekt będzie obejmować następujące etapy: (real time work)
1. Wybór datasetu: https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews (pliki 'Books_rating.csv' z recenzjami oraz 'books_data.csv' z autorami, gatunkami i linkami – po wczytaniu łączymy je po tytule książki); ✅
2. Uzupełnienie danych istotnych dla recenzji – usunięcie wierszy gdzie jest dużo NaNów, a dla zmiennych liczbowych uśrednienie lub mediana, o ile braków nie jest zbyt dużo (w przeciwnym razie kolumnę pomijamy). Braki w autorach i gatunkach najprawdopodobniej usuwamy; ✅ 
3. Wizualizacja wstępna, analiza wniosków na Colabie;✅ 
4. Analiza recenzji: 1) przypisanie sentymentu słowom oraz nauczenie modelu rozumienia tekstu – zamiana recenzji na liczby (np. TF-IDF) i nauczenie klasyfikatora na podstawie ocen 'review/score'  ; 2) uśrednienie ocen ('ratings') dla każdej książki; ✅
5. Rekomendacja książek na podstawie autorów, gatunku, ocen oraz słów kluczowych i podobieństwa – grupowanie książek za pomocą K-means, a następnie wybór najbliższych książek w klastrze podobieństwem cosinusowym. (W trakcie)
6. Na koniec sprawdzamy, czy rekomendacje mają sens - nowy notebook w Colabie - wizualizacja wybranych rekomendacji – np. wyświetlenie autorów, tytułu oraz linku do strony książki lub jej podglądu online;
7. Napisanie testów;
8. Ostateczne sprawdzenie wszystkiego.




Najważniejsze wyniki: * w trakcie * 
