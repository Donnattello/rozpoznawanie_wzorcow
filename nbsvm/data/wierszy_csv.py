
import os
import tkinter as tk
from tkinter import filedialog

def analizuj_plik(sciezka):
    suma_slow = 0
    liczba_linii = 0

    print("\n" + "=" * 50)
    print("PLIK:", os.path.basename(sciezka))
    print("=" * 50)

    with open(sciezka, "r", encoding="utf-8-sig") as plik:
        for numer, linia in enumerate(plik, start=1):
            liczba = len(linia.split())
            suma_slow += liczba
            liczba_linii += 1

            print(f"Linia {numer}: {liczba} słów")

    print("-" * 50)
    print("Liczba linii:", liczba_linii)
    print("Łączna liczba słów:", suma_slow)

    if liczba_linii > 0:
        srednia = suma_slow / liczba_linii
        print(f"Średnia słów na linię: {srednia:.2f}")
    else:
        print("Plik jest pusty.")

    return suma_slow, liczba_linii


# Wybór dwóch plików
root = tk.Tk()
root.withdraw()

print("Wybierz PIERWSZY plik tekstowy")

plik1 = filedialog.askopenfilename(
    title="Wybierz pierwszy plik",
    filetypes=[("Pliki tekstowe", "*.txt"), ("Wszystkie pliki", "*.*")]
)

if not plik1:
    print("Nie wybrano pierwszego pliku.")
    raise SystemExit

print("Wybierz DRUGI plik tekstowy")

plik2 = filedialog.askopenfilename(
    title="Wybierz drugi plik",
    filetypes=[("Pliki tekstowe", "*.txt"), ("Wszystkie pliki", "*.*")]
)

if not plik2:
    print("Nie wybrano drugiego pliku.")
    raise SystemExit

# Analiza
wynik1 = analizuj_plik(plik1)
wynik2 = analizuj_plik(plik2)

# Średnia łączna
suma = wynik1[0] + wynik2[0]
linie = wynik1[1] + wynik2[1]

print("\n" + "=" * 50)
print("PODSUMOWANIE OBU PLIKÓW")
print("=" * 50)
print("Łączna liczba słów:", suma)
print("Łączna liczba linii:", linie)

if linie > 0:
    print(f"Średnia dla obu plików: {suma / linie:.2f}")

print("\nKONIEC ANALIZY")
