"""Soumission Daher : LightGBM qui prédit la baisse de SoH depuis le dernier check-up connu."""
from copy import copy
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from methode import variables_cellule, variables_cibles

DOSSIER = Path(__file__).resolve().parent


class Modele:
    def __init__(self, booster):
        self.booster = booster
        self.variables = booster.feature_name()

    def __deepcopy__(self, memo):
        # Le booster est en lecture seule : on le partage au lieu de le recopier pour chaque cellule.
        return copy(self)


def load_model():
    return Modele(lgb.Booster(model_file=str(DOSSIER / "modele.txt")))


def predict(model, history_df, target_efc):
    cibles = np.asarray(target_efc, dtype=float)
    if cibles.size == 0:
        return np.zeros(0)

    # Les lignes arrivent du JSON : tout convertir en nombres (None → NaN, booléens → 0/1)
    historique = history_df.apply(lambda s: pd.to_numeric(s, errors="coerce")).astype(float)

    origine = variables_cellule(historique).iloc[-1]          # la dernière ligne est l'origine
    X = variables_cibles(origine, cibles)[model.variables].astype("float32")
    baisse = np.clip(model.booster.predict(X), 0.0, None)

    soh = origine["soh_last_cu"] - baisse
    soh = np.where(np.isfinite(soh), soh, origine["soh_last_cu"]) 
    return np.clip(soh, 0.0, 110.0)
