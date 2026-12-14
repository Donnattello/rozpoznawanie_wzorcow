"""
Generowanie wykresów z wyników klasyfikacji binarnej (MNB / SVM / NBSVM).

Wymagane pliki CSV (w folderze DATA_DIR):
  fold_results_RT-s.csv, fold_results_RT-2k.csv
      kolumny: Method, Fold, Accuracy, Precision, Recall, F1
  fold_results_training_sizes_RT-s.csv, fold_results_training_sizes_RT-2k.csv
      kolumny: Training_Percentage, Method, Fold, Accuracy, Precision, Recall, F1

Instalacja bibliotek:  pip install pandas numpy matplotlib
Uruchomienie:          python generuj_wykresy.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------- USTAWIENIA ------------------------------
DATA_DIR = "."          # folder z plikami CSV
OUT_DIR = "."           # folder, do którego zapisują się wykresy
DPI = 200
METRIC = "Accuracy"     # można zmienić na "F1", "Precision" lub "Recall"

DATASETS = {
    "RT-s": "RT-s (krótkie recenzje, ~10 tys.)",
    "RT-2k": "RT-2k (długie recenzje, 2 tys.)",
}
ORDER = ["MNB-uni", "MNB-bi", "SVM-uni", "SVM-bi", "NBSVM-uni", "NBSVM-bi"]
FAMILIES = ["MNB", "SVM", "NBSVM"]
COLORS = {"MNB": "#1f77b4", "SVM": "#d62728", "NBSVM": "#2ca02c"}

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ----------------------------- WCZYTANIE -------------------------------
def load_data():
    cv, ts = {}, {}
    for key in DATASETS:
        cv[key] = pd.read_csv(os.path.join(DATA_DIR, f"fold_results_{key}.csv"))
        ts[key] = pd.read_csv(
            os.path.join(DATA_DIR, f"fold_results_training_sizes_{key}.csv")
        )
    return cv, ts


# ----------------------- WYKRES 1: KRZYWE UCZENIA ----------------------
def wykres_krzywe_uczenia(ts):
    """Średnia metryka (± odch. std z foldów) w funkcji % danych treningowych."""
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (key, title) in zip(axs, DATASETS.items()):
        d = ts[key]
        for m in ORDER:
            s = (d[d.Method == m]
                 .groupby("Training_Percentage")[METRIC]
                 .agg(["mean", "std"]) * 100)
            fam = m.split("-")[0]
            bigram = m.endswith("bi")
            ax.errorbar(
                s.index, s["mean"], yerr=s["std"],
                color=COLORS[fam],
                ls="-" if bigram else "--",       # bigramy ciągłą, unigramy przerywaną
                marker="o" if bigram else "s",
                capsize=3, lw=2, alpha=0.9, label=m,
            )
        ax.set_xticks([10, 30, 100])
        ax.set_xlabel("% danych treningowych w foldzie")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel(f"{METRIC} [%] (średnia ± odch. std z 10 foldów)")
    axs[1].legend(title="Metoda", loc="lower right", ncol=2, fontsize=9)
    fig.suptitle("Wpływ ilości danych treningowych na dokładność", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "wykres1_krzywe_uczenia.png"), dpi=DPI)
    plt.close(fig)


# -------------------- WYKRES 2: PORÓWNANIE METOD (CV) ------------------
def wykres_porownanie_metod(cv):
    """Słupki: metody x (unigramy / unigramy+bigramy), średnia ± odch. std."""
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    w = 0.36
    for ax, (key, title) in zip(axs, DATASETS.items()):
        d = cv[key]
        for j, (suffix, hatch) in enumerate([("uni", ""), ("bi", "//")]):
            mu = [d[d.Method == f"{f}-{suffix}"][METRIC].mean() * 100 for f in FAMILIES]
            sd = [d[d.Method == f"{f}-{suffix}"][METRIC].std() * 100 for f in FAMILIES]
            bars = ax.bar(
                np.arange(len(FAMILIES)) + (j - 0.5) * w, mu, w,
                yerr=sd, capsize=4,
                color=[COLORS[f] for f in FAMILIES],
                hatch=hatch, edgecolor="black" if hatch else "white", alpha=0.85,
            )
            for b, v in zip(bars, mu):          # wartości na słupkach
                ax.text(b.get_x() + b.get_width() / 2, 60.5, f"{v:.1f}",
                        ha="center", color="white", fontweight="bold", fontsize=9)
        ax.set_xticks(range(len(FAMILIES)))
        ax.set_xticklabels(FAMILIES)
        ax.set_title(title)
        ax.set_ylim(60, 95)
        ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylabel(f"{METRIC} [%] (średnia ± odch. std)")
    axs[1].legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, fc="gray", ec="white", label="unigramy"),
            plt.Rectangle((0, 0), 1, 1, fc="gray", ec="black", hatch="//",
                          label="unigramy + bigramy"),
        ],
        loc="upper left",
    )
    fig.suptitle("Porównanie metod – 10-fold cross-validation (100% treningu)",
                 fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "wykres2_porownanie_metod.png"), dpi=DPI)
    plt.close(fig)


# -------------------- WYKRES 3: ROZRZUT WYNIKÓW PO FOLDACH --------------
def wykres_rozrzut_foldow(cv):
    """Boxploty + pojedyncze punkty (1 punkt = 1 fold)."""
    rng = np.random.default_rng(0)               # stały seed => te same pozycje punktów
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (key, title) in zip(axs, DATASETS.items()):
        d = cv[key]
        data = [d[d.Method == m][METRIC] * 100 for m in ORDER]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6,
                        medianprops=dict(color="black"))
        for patch, m in zip(bp["boxes"], ORDER):
            patch.set_facecolor(COLORS[m.split("-")[0]])
            patch.set_alpha(0.7 if m.endswith("bi") else 0.35)
        for i, x in enumerate(data, start=1):
            ax.scatter(rng.normal(i, 0.06, len(x)), x, color="k", s=12, zorder=3)
        ax.set_xticks(range(1, len(ORDER) + 1))
        ax.set_xticklabels(ORDER, rotation=30)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylabel(f"{METRIC} [%] w pojedynczych foldach")
    fig.suptitle("Rozrzut wyników między foldami (10-fold CV)", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "wykres3_rozrzut_foldow.png"), dpi=DPI)
    plt.close(fig)


# --------------------------------- MAIN --------------------------------
if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    cv_data, ts_data = load_data()
    wykres_krzywe_uczenia(ts_data)
    wykres_porownanie_metod(cv_data)
    wykres_rozrzut_foldow(cv_data)
    print("Gotowe – wykresy zapisane w:", os.path.abspath(OUT_DIR))
