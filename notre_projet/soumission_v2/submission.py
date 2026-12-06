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
