"""Construit un dossier de soumission pour le modèle gagnant du duel, et le fait noter par le juge.

    python construire_v2.py --composants huber,l1 --phase test   # appris sur 105 cellules, noté sur les 26 de test
    python construire_v2.py --composants huber,l1 --phase final  # appris sur les 131 cellules -> notre_projet/soumission_v2

Composants possibles : huber, l1, hyb_huber, hyb_l1. Plusieurs composants = moyenne des baisses.
La courbe est rendue monotone après coup (comme les combinaisons du duel) sauf avec --sans-monotonie.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
PROJET = RACINE / "notre_projet"
sys.path.insert(0, str(PROJET / "notebooks"))
sys.path.insert(0, str(PROJET / "soumission"))
from methode import FENETRE, jeu_entrainement, plafonner, variables_cellule  # noqa: E402
from utils import ModeleLGBM  # noqa: E402
from physique import LoiPhysique, variables_physiques, VARIABLES_PHYSIQUES  # noqa: E402

PLATING = ["risque_plating_recent", "risque_plating_vie", "dose_plating", "dose_plating_a_venir"]
JUGE = RACINE / "for_students" / "evaluate_future_soh.py"


def variables_plating(df, seuil=25.0):
    """Copie de la cellule 21 d'ameliorations.ipynb."""
    morceaux = []
    for cid, g in df.sort_values(["cell_id", "point_index"]).groupby("cell_id", sort=False):
        g = g.reset_index(drop=True)
        capacite = variables_cellule(g)["capacite"]
        risque = (g["i_rms"] / capacite) * (seuil - g["t_mean"]).clip(lower=0)
        morceaux.append(pd.DataFrame({
            "cell_id": cid, "i_origine": np.arange(len(g)),
            "risque_plating_recent": risque.rolling(FENETRE, min_periods=1).mean(),
            "risque_plating_vie": risque.expanding().mean(),
            "dose_plating": (risque * g["delta_EFC"]).fillna(0).cumsum(),
        }))
    return pd.concat(morceaux, ignore_index=True)


def ajouter_plating(X, plating):
    X = X.copy()
    cols = PLATING[:3]
    X[cols] = X[["cell_id", "i_origine"]].merge(plating, on=["cell_id", "i_origine"], how="left")[cols].to_numpy()
    X["dose_plating_a_venir"] = X["risque_plating_recent"] * X["horizon"]
    return X


SUBMISSION = '''\
"""Soumission Daher v2 : moyenne de modèles qui prédisent la baisse de SoH depuis le dernier check-up connu."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from methode import FENETRE, variables_cellule, variables_cibles

DOSSIER = Path(__file__).resolve().parent
CONFIG = json.loads((DOSSIER / "config.json").read_text(encoding="utf-8"))


class Modele:
    def __init__(self):
        self.composants = []
        for c in CONFIG["composants"]:
            booster = lgb.Booster(model_file=str(DOSSIER / c["fichier"]))
            loi = None
            if c["hybride"]:
                from physique import LoiPhysique
                loi = LoiPhysique()
                loi.params = c["loi"]
            self.composants.append((booster, loi))

    def __deepcopy__(self, memo):
        return self  # lecture seule : rien ne change entre deux cellules


def load_model():
    return Modele()


def _plating(historique, v, seuil=25.0):
    """Risque de dépôt de lithium de la dernière ligne (même calcul qu'à l'entraînement)."""
    risque = (historique["i_rms"] / v["capacite"]) * (seuil - historique["t_mean"]).clip(lower=0)
    return {
        "risque_plating_recent": risque.rolling(FENETRE, min_periods=1).mean().iloc[-1],
        "risque_plating_vie": risque.expanding().mean().iloc[-1],
        "dose_plating": (risque * historique["delta_EFC"]).fillna(0).cumsum().iloc[-1],
    }


def predict(model, history_df, target_efc):
    cibles = np.asarray(target_efc, dtype=float)
    if cibles.size == 0:
        return np.zeros(0)
    historique = history_df.apply(lambda s: pd.to_numeric(s, errors="coerce")).astype(float).reset_index(drop=True)
    v = variables_cellule(historique)
    origine = v.iloc[-1]
    X = variables_cibles(origine, cibles)
    if any(loi is not None for _, loi in model.composants):
        for nom, valeur in _plating(historique, v).items():
            X[nom] = valeur
        X["dose_plating_a_venir"] = X["risque_plating_recent"] * X["horizon"]

    baisses = []
    for booster, loi in model.composants:
        if loi is None:
            b = booster.predict(X[booster.feature_name()].astype("float32"))
        else:
            from physique import variables_physiques
            Xp = variables_physiques(X, loi)
            b = Xp["phys_baisse"].to_numpy() + booster.predict(Xp[booster.feature_name()].astype("float32"))
        baisses.append(b)
    baisse = np.clip(np.nan_to_num(np.mean(baisses, axis=0), nan=0.0), 0.0, None)
    if CONFIG["monotone"]:
        ordre = np.argsort(cibles, kind="stable")
        baisse[ordre] = np.maximum.accumulate(baisse[ordre])     # le SoH prédit ne remonte pas
    soh = origine["soh_last_cu"] - baisse
    soh = np.where(np.isfinite(soh), soh, origine["soh_last_cu"])
    return np.clip(soh, 0.0, 110.0)
'''


def entrainer(composants, df):
    debut = time.time()
    X, variables = jeu_entrainement(df)
    X = plafonner(X, 4000)
    if any(c.startswith("hyb") for c in composants):
        X = ajouter_plating(X, variables_plating(df))
    y, w = X["baisse"].to_numpy(), X["poids"].to_numpy()
    print(f"paires : {len(X):,} ({X['cell_id'].nunique()} cellules), préparées en {time.time() - debut:.0f} s", flush=True)
    sortie = []
    for c in composants:
        t = time.time()
        reglages = {"objective": "regression_l1"} if c.endswith("l1") else {}
        if c in ("huber", "l1"):
            m = ModeleLGBM(variables, **reglages, **({"monotone": False} if c == "l1" else {})).fit(X[variables], y, w)
            sortie.append({"nom": c, "booster": m.booster, "hybride": False})
        else:
            vars_h = variables + PLATING + VARIABLES_PHYSIQUES
            loi = LoiPhysique().fit(X, y, w)
            Xp = variables_physiques(X, loi)
            m = ModeleLGBM(vars_h, monotone=False, **reglages).fit(Xp[vars_h], y - Xp["phys_baisse"].to_numpy(), w)
            sortie.append({"nom": c, "booster": m.booster, "hybride": True,
                           "loi": {k: float(v) for k, v in loi.params.items()}})
        print(f"  {c} entraîné en {time.time() - t:.0f} s", flush=True)
    return sortie, time.time() - debut


def ecrire(dossier, modeles, monotone):
    dossier.mkdir(parents=True, exist_ok=True)
    shutil.copy(PROJET / "soumission" / "methode.py", dossier)
    config = {"monotone": monotone, "composants": []}
    hybride = False
    for m in modeles:
        fichier = f"{m['nom']}.txt"
        m["booster"].save_model(str(dossier / fichier))
        config["composants"].append({"fichier": fichier, "hybride": m["hybride"], "loi": m.get("loi")})
        hybride |= m["hybride"]
    (dossier / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (dossier / "submission.py").write_text(SUBMISSION, encoding="utf-8")
    req = ["lightgbm==4.7.0", "numpy", "pandas"]
    if hybride:
        # physique.py importe scipy seulement pour l'apprentissage : on le rend paresseux dans la copie
        texte = (PROJET / "notebooks" / "physique.py").read_text(encoding="utf-8")
        texte = texte.replace("from scipy.optimize import least_squares\n", "")
        texte = texte.replace("        rng = np.random.default_rng(self.graine)\n",
                              "        from scipy.optimize import least_squares\n        rng = np.random.default_rng(self.graine)\n", 1)
        (dossier / "physique.py").write_text(texte, encoding="utf-8")
    (dossier / "requirements.txt").write_text("\n".join(req) + "\n", encoding="utf-8")


def noter(dossier):
    # en phase finale, les 26 cellules de validation sont dans l'apprentissage : ce rapport vérifie
    # seulement que la soumission tourne, on ne le garde pas à côté du vrai rapport de test
    rapport = Path(tempfile.mkdtemp(prefix="rapport_")) / "rapport.json"
    t = time.time()
    subprocess.run([sys.executable, str(JUGE), "--data-dir", str(PROJET / "validation"), "--report", str(rapport),
                    "--", sys.executable, str(JUGE), "--worker", str(dossier / "submission.py")],
                   check=True, capture_output=True)
    r = json.loads(rapport.read_text(encoding="utf-8"))
    r["duree_totale_s"] = time.time() - t
    return r


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--composants", required=True)
    a.add_argument("--phase", choices=["test", "final"], required=True)
    a.add_argument("--sans-monotonie", action="store_true")
    args = a.parse_args()
    composants = args.composants.split(",")

    if args.phase == "test":
        df = pd.read_parquet(PROJET / "validation" / "train_dev.parquet")
        dossier = Path(tempfile.mkdtemp(prefix="v2_test_")) / "soumission"
    else:
        df = pd.read_parquet(RACINE / "for_students" / "train.parquet")
        dossier = PROJET / "soumission_v2"
        assert not dossier.exists(), f"{dossier} existe déjà"
    print(f"{args.phase} : {df['cell_id'].nunique()} cellules, composants {composants}", flush=True)
    modeles, duree = entrainer(composants, df)
    ecrire(dossier, modeles, monotone=not args.sans_monotonie)
    print(f"entraînement total : {duree:.0f} s -> {dossier}", flush=True)
    r = noter(dossier)
    print(json.dumps({k: r[k] for k in ("mae_macro_cell_pts", "mae_by_domain_pts", "inference_seconds", "n_cells", "n_pairs")
                      if k in r} | {"entrainement_s": round(duree), "juge_total_s": round(r["duree_totale_s"])},
                     ensure_ascii=False, indent=1), flush=True)
