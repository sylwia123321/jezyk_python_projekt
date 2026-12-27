# jezyk_python_projekt



**Wybrany temat projektu:** Analiza recenzji książek oraz ich rekomendacja.

Autorzy:
- Sylwia Wójs
- Gabriela Oracz
- Liliia Nakonechna


Miejsce pierwszych pomysłów (bałagan twórczy): https://colab.research.google.com/drive/1x4MpsCJqCmkBeYS00JPCn4BTG3FLKiiM?usp=sharing

Opis projektu: Analiza recenzji książek (odfiltrowano wyłącznie w języku angielskim) z Kaggle różnych gatunków. Liczenie sentymentu i statystyk, klastrowanie tytułów (K-Means na cechach TF-IDF i metrykach) oraz rekomendacje wewnątrz klastra.

Cel projektu: Zbadać recenzje, policzyć statystyki oraz podzielić książki na klastry. Rekomendacja książek w ramach wybranego klastra na podstawie cosine similarity.

Źródło i opis wykorzystanych danych: 


Najważniejsze funkcjonalności:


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



Uruchomienie projektu: Uruchomienie pliku main oraz odpowiednich komórek w Colabie.



Projekt będzie obejmować następujące etapy: (Krótki opis struktury w real time)
1. Wybór datasetu: https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews (pliki 'Books_rating.csv' z recenzjami oraz 'books_data.csv' z autorami, gatunkami i linkami – po wczytaniu łączymy je po tytule książki); ✅
2. Uzupełnienie danych istotnych dla recenzji – usunięcie wierszy gdzie jest dużo NaNów, a dla zmiennych liczbowych uśrednienie lub mediana, o ile braków nie jest zbyt dużo (w przeciwnym razie kolumnę pomijamy). Braki w autorach i gatunkach najprawdopodobniej usuwamy; 🔹
3. Wizualizacja wstępna, analiza wniosków na Colabie - w trakcie 🟢
4. Analiza recenzji: 1) przypisanie sentymentu słowom oraz nauczenie modelu rozumienia tekstu – zamiana recenzji na liczby (np. TF-IDF) i nauczenie klasyfikatora na podstawie ocen 'review/score' - punkt następny 🔹 ; 2) uśrednienie ocen ('ratings') dla każdej książki - ✅;
5. Rekomendacja książek na podstawie autorów, gatunku, ocen oraz słów kluczowych i podobieństwa – grupowanie książek za pomocą K-means, a następnie wybór najbliższych książek w klastrze - raczej podobieństwem cosinusowym. Na koniec sprawdzamy, czy rekomendacje mają sens;
6. Wizualizacja wybranych rekomendacji – np. wyświetlenie autorów, tytułu oraz linku do strony książki lub jej podglądu online;
7. **OPCJONALNIE** (jeśli starczy czasu): wizualizacja projektu na stronie internetowej przy użyciu HTML i CSS.




Najważniejsze wyniki: * w trakcie * 
