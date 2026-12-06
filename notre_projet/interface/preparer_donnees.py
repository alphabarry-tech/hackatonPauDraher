"""Prépare les données de l'interface : courbes réelles et prédictions sur les 26 cellules de test.

Le modèle est entraîné sur les 105 cellules de train_dev uniquement : les 26 cellules affichées
n'ont jamais été vues. Les paires (origine, cible) sont celles du juge (une origine toutes les
8 lignes, une cible toutes les 8 lignes).

Sortie : interface/donnees.js (chargé par index.html, qui marche sans serveur ni internet).

    python interface/preparer_donnees.py          # depuis notre_projet/
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI.parent / "notebooks"))
sys.path.insert(0, str(ICI.parent))
from utils import charger_donnees, preparer_jeux, nom_court, soh_depuis_baisse  # noqa: E402
from construire_v2 import entrainer, ajouter_plating, variables_plating  # noqa: E402
from physique import LoiPhysique, variables_physiques  # noqa: E402

N_ORIGINES = 14        # origines gardées par cellule (réparties sur toute la vie)
N_POINTS_COURBE = 300  # points de la courbe réelle affichée
N_POINTS_PREDICTION = 80
SEUIL_FROID = 25.0     # °C : en dessous, le risque de dépôt de lithium augmente


def rendre_monotone(X, baisse):
    """Maximum cumulé de la baisse le long de chaque courbe prédite (une origine, cibles croissantes)."""
    t = X[["cell_id", "i_origine", "efc_cible"]].assign(baisse=np.clip(baisse, 0, None))
    t = t.sort_values(["cell_id", "i_origine", "efc_cible"])
    return t.groupby(["cell_id", "i_origine"])["baisse"].cummax().reindex(X.index).to_numpy()


def reduire(n, k):
    """k indices répartis régulièrement parmi n (tous si n <= k)."""
    return np.unique(np.linspace(0, n - 1, min(n, k)).round().astype(int))


def arrondir(valeurs, chiffres=2):
    return [None if not np.isfinite(v) else round(float(v), chiffres) for v in valeurs]


debut = time.time()
_, X_test, VARIABLES = preparer_jeux()
df_train, df_test = charger_donnees()

# Modèle final : moyenne de LightGBM Huber, LightGBM L1 et de l'hybride (loi physique + LightGBM),
# appris comme la soumission (construire_v2.py), puis monotonie après coup
modeles, _ = entrainer(["huber", "l1", "hyb_huber"], df_train)
print(f"modèles entraînés en {time.time() - debut:.0f} s", flush=True)

X_test = ajouter_plating(X_test, variables_plating(df_test))
baisses = []
for m in modeles:
    if m["hybride"]:
        loi = LoiPhysique()
        loi.params = m["loi"]
        Xp = variables_physiques(X_test, loi)
        baisses.append(Xp["phys_baisse"].to_numpy() + m["booster"].predict(Xp[m["booster"].feature_name()]))
    else:
        baisses.append(m["booster"].predict(X_test[m["booster"].feature_name()]))
baisse = np.mean(baisses, axis=0)
X_test["soh_predit"] = soh_depuis_baisse(X_test, rendre_monotone(X_test, baisse))
X_test["erreur"] = (X_test["soh_predit"] - X_test["soh_cible"]).abs()
X_test["risque"] = X_test["c_rate_recent"] * (SEUIL_FROID - X_test["t_mean_recent"]).clip(lower=0)

# Score du juge : erreur moyenne par cellule (pondérée comme le juge : chaque paire compte pareil dans sa cellule)
erreur_cellule = X_test.groupby("cell_id")["erreur"].mean()
print(f"MAE macro sur les 26 cellules : {erreur_cellule.mean():.3f}", flush=True)

cellules = []
for cid, g in df_test.sort_values(["cell_id", "point_index"]).groupby("cell_id", sort=False):
    g = g.reset_index(drop=True)
    p = X_test[X_test["cell_id"] == cid]
    garde = reduire(len(g), N_POINTS_COURBE)
    cu = g[g["has_cu"] == 1]
    origines = []
    toutes = np.sort(p["i_origine"].unique())
    for o in toutes[reduire(len(toutes), N_ORIGINES)]:
        q = p[p["i_origine"] == o].sort_values("efc_cible")
        r = q.iloc[reduire(len(q), N_POINTS_PREDICTION)]
        premiere = q.iloc[0]
        origines.append({
            "efc": round(float(premiere["efc_origine"]), 1),
            "soh_cu": round(float(premiere["soh_last_cu"]), 2),
            "efc_cu": round(float(premiere["efc_last_cu"]), 1),
            "t": round(float(premiere["t_mean_recent"]), 1),
            "c_rate": round(float(premiere["c_rate_recent"]), 2),
            "risque": round(float(premiere["risque"]), 2),
            "erreur": round(float(q["erreur"].mean()), 2),
            "efc_cible": arrondir(r["efc_cible"], 1),
            "soh_predit": arrondir(r["soh_predit"]),
        })
    cellules.append({
        "id": cid.replace("cell_", "")[:8],
        "type": nom_court(g["domain_id"].iloc[0]),
        "t_moy": round(float(g["t_mean"].mean()), 1),
        "efc_max": round(float(g["EFC"].max()), 0),
        "soh_fin": round(float(g["soh_pct"].dropna().iloc[-1]), 1),
        "erreur": round(float(erreur_cellule[cid]), 2),
        "risque_max": round(float(p["risque"].max()), 2),
        "courbe_efc": arrondir(g["EFC"].iloc[garde], 1),
        "courbe_soh": arrondir(g["soh_pct"].iloc[garde]),
        "cu_efc": arrondir(cu["EFC"], 1),
        "cu_soh": arrondir(cu["soh_last_cu"]),
        "origines": origines,
    })

infos = {"mae_macro": round(float(erreur_cellule.mean()), 3), "n_cellules": len(cellules),
         "modele": "moyenne LightGBM Huber + LightGBM L1 + hybride loi physique, monotone",
         "entrainement": f"{df_train['cell_id'].nunique()} cellules (train_dev)"}
(ICI / "donnees.js").write_text("window.DONNEES = " + json.dumps({"infos": infos, "cellules": cellules}) + ";\n")
print(f"interface/donnees.js écrit : {len(cellules)} cellules, {time.time() - debut:.0f} s", flush=True)
