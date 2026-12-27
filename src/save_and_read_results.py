from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


results_dir = Path("results")

# tu lepiej ze słowników skorzystać moim zdaniem

savers = {"csv": lambda data, path: data.to_csv(path, index = False),
          "pkl": lambda data, path: data.to_pickle(path),
          "npy": lambda data, path: np.save(path, data) , # npy - typ danych do odczytu z numpy 
          "pdf": lambda fig, path: (fig.savefig(path, dpi=300, bbox_inches = "tight"), plt.close(fig)),
          "txt": lambda text, path: Path(path).write_text(text, encoding = "utf-8")
          }

loaders = {"csv": pd.read_csv,
          "pkl": pd.read_pickle,
          "npy": np.load, # npy - typ danych do odczytu z numpy 
          # pdf oraz txt nie przydadzą się do ładowania, tylko do odczytu ręcznie, więc tu nic nie dodaję 
          }



def get_path(results, format, results_dir):
    """Przekształca scieżkę katalogu i sprawdza format"""
    if format not in savers:
        raise ValueError(f"Nieznany format {format}! Dostępne: {sorted(savers)}")
    return  Path(results_dir) / f"{results}.{format}"


def save_results(results, format, file_name, results_dir = results_dir):
    """Zapisuje wyniki do pliku wybranego formatu w folderze results."""
    path = get_path(file_name, format, results_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)#tworzenie results/
        savers[format](results, path)
    except OSError as exc:
        raise RuntimeError(f"Nie udało się zapisać wyników do '{path}'.") from exc
    print(f"Zapisano do: {path}.")
    return path


def load_results(format, file_name, results_dir = results_dir):
    """Wczytuje wszystkie dane"""
    path = get_path(file_name, format, results_dir)
    if format not in loaders:
        raise ValueError(f"Format '{format}' nie ma odczytu. Dostępne: {sorted(loaders)}")
    try:
        return loaders[format](path)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Nie udało się wczytać '{path}'") from exc 