"""Teste submission.py sur des cas limites que le serveur pourrait envoyer.

Depuis la racine du projet :
    uv run python notre_projet/tester_cas_limites.py
"""
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "notre_projet" / "soumission"))
import submission  # noqa: E402

COLONNES = json.loads((RACINE / "for_students" / "schema.json").read_text(encoding="utf-8-sig"))["features"]
df = pd.read_parquet(RACINE / "notre_projet" / "validation" / "test.parquet").sort_values(["cell_id", "point_index"])
cellule = df[df["cell_id"] == df["cell_id"].value_counts().index[0]].reset_index(drop=True)   # la plus longue


def comme_le_serveur(lignes):
    """Passe les lignes par le JSON, exactement comme le juge (None pour les valeurs manquantes)."""
    valeurs = json.loads(lignes[COLONNES].to_json(orient="values", double_precision=15))
    return pd.DataFrame(valeurs, columns=COLONNES)


modele = submission.load_model()
cas = {}

h = comme_le_serveur(cellule.iloc[:1])
cas["Historique d'une seule ligne"] = (h, cellule["EFC"].iloc[[8, 400, 2000]].to_numpy())

h = cellule.iloc[:50].copy()
h[["soh_last_cu", "EFC_last_cu"]] = np.nan
h["has_cu"] = False
cas["Aucun check-up (has_cu = False)"] = (comme_le_serveur(h), np.array([60.0, 300.0, 1500.0]))

h = cellule.iloc[:200].copy()
h.loc[h.index[-20:], ["t_mean", "i_rms", "soc_mean", "charge_Ah"]] = np.nan
cas["Valeurs manquantes dans l'historique"] = (comme_le_serveur(h), np.array([220.0, 800.0]))

h = cellule.iloc[:120].copy()
h.loc[h.index[-40:], ["delta_EFC", "charge_Ah", "discharge_Ah", "i_rms"]] = 0.0
h.loc[h.index[-40:], "rest_fraction"] = 1.0
h.loc[h.index[-40:], "EFC"] = h["EFC"].iloc[-41]
cas["Stockage (l'EFC n'avance plus)"] = (comme_le_serveur(h), np.array([h["EFC"].iloc[-1] + 10, h["EFC"].iloc[-1] + 500]))

h = comme_le_serveur(cellule.iloc[:100])
cas["Cible très lointaine (20 000 EFC)"] = (h, np.array([200.0, 5000.0, 20000.0]))
cas["Aucune cible"] = (h, np.array([]))

ok = True
for nom, (historique, cibles) in cas.items():
    try:
        p = submission.predict(deepcopy(modele), historique.copy(), cibles)
        valide = p.shape == cibles.shape and np.isfinite(p).all()
        decroissant = bool(np.all(np.diff(p) <= 1e-9))
        ok &= valide
        print(f"{'OK ' if valide else 'ERREUR'} {nom:40s} → {np.round(p, 2)}"
              f"{'' if decroissant or len(p) < 2 else '  (attention : le SoH remonte)'}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"ERREUR {nom:40s} → {type(e).__name__}: {e}")

# Temps : une cellule complète, une origine toutes les 8 lignes, comme le juge
debut = time.time()
m = deepcopy(modele)
n = len(cellule)
for o in range(0, n, 8):
    cibles = cellule["EFC"].to_numpy()[np.arange(o + 8, n, 8)]
    if len(cibles):
        submission.predict(m, cellule.iloc[:o + 1][COLONNES].copy(), cibles)
print(f"\nTemps pour la cellule la plus longue ({n} lignes, {n // 8} origines) : {time.time() - debut:.1f} s")
print("\nTous les cas limites passent." if ok else "\nAu moins un cas limite échoue.")
