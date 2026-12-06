"""Code commun à l'entraînement (entrainer.py) et à la prédiction (submission.py).

Toutes les variables sont calculées uniquement à partir de l'historique jusqu'à l'origine,
pour que l'entraînement et le serveur voient exactement la même chose.
"""
import numpy as np
import pandas as pd

FENETRE = 32   # nombre de lignes pour les moyennes « récentes »
CONDITIONS = ["t_mean", "t_min", "t_max", "i_rms", "soc_mean", "soc_std", "rest_fraction", "v_mean", "v_std"]
MONOTONES = {"horizon": 1, "efc_depuis_cu": 1, "efc_cible": 1, "baisse_si_pente_1": 1, "jours_projetes": 1}
PARAMS = dict(
    objective="huber", alpha=1.0, metric="l1",
    learning_rate=0.05, num_leaves=31, min_child_samples=100,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=127,
    monotone_constraints_method="basic", verbose=-1, seed=0,
)
N_ARBRES = 1268  


def pente(soh_a, efc_a, soh_b, efc_b):
    """Points de SoH perdus par EFC entre un check-up a (ancien) et un check-up b (récent)."""
    d = efc_b - efc_a
    return ((soh_a - soh_b) / d).where(d > 1)


def variables_cellule(g):
    """Variables de chaque ligne d'UNE cellule (lignes dans l'ordre chronologique),
    calculées seulement avec cette ligne et les précédentes."""
    g = g.reset_index(drop=True)
    v = pd.DataFrame(index=g.index)
    soh_cu = g["soh_last_cu"].fillna(100.0)        
    efc_cu = g["EFC_last_cu"].fillna(0.0)         
    heures = (g["age_days"] * 24).clip(lower=1e-3)

    v["efc"] = g["EFC"]
    v["age"] = g["age_days"]
    v["soh_last_cu"] = soh_cu
    v["efc_last_cu"] = efc_cu
    v["efc_depuis_cu_origine"] = g["EFC"] - efc_cu
    v["baisse_totale"] = 100.0 - soh_cu

    nouveau = efc_cu.ne(efc_cu.shift())
    v["n_cu"] = nouveau.cumsum()
    cu = pd.DataFrame({"soh": soh_cu[nouveau], "efc": efc_cu[nouveau]})
    for k in (1, 2):
        cu[f"soh_p{k}"] = cu["soh"].shift(k)
        cu[f"efc_p{k}"] = cu["efc"].shift(k)
    cu = cu.reindex(g.index).ffill()
    premier_soh = pd.Series(soh_cu.iloc[0], index=g.index)
    premier_efc = pd.Series(efc_cu.iloc[0], index=g.index)
    v["pente_cu_1"] = pente(cu["soh_p1"], cu["efc_p1"], soh_cu, efc_cu)
    v["pente_cu_2"] = pente(cu["soh_p2"], cu["efc_p2"], soh_cu, efc_cu)
    v["pente_cu_debut"] = pente(premier_soh, premier_efc, soh_cu, efc_cu)
    v["acceleration"] = v["pente_cu_1"] - v["pente_cu_debut"]

    for c in CONDITIONS:
        v[f"{c}_recent"] = g[c].rolling(FENETRE, min_periods=1).mean()
        v[f"{c}_vie"] = g[c].expanding().mean()

    v["efc_par_jour"] = g["EFC"] / g["age_days"].clip(lower=1e-3)
    efc_recent = g["delta_EFC"].rolling(FENETRE, min_periods=1).sum()
    jours_recent = g["duration_hours"].rolling(FENETRE, min_periods=1).sum() / 24
    v["efc_par_jour_recent"] = efc_recent / jours_recent.clip(lower=1e-3)

    for c in ["high_soc", "hot", "cold", "high_c_rate"]:
        v[f"part_{c}"] = g[f"{c}_hours_cumulative"] / heures

    capacite = (g["charge_Ah"] + g["discharge_Ah"]) / (2 * g["delta_EFC"])
    v["capacite"] = capacite.where(g["delta_EFC"] > 0.5).expanding().median()
    v["c_rate_recent"] = v["i_rms_recent"] / v["capacite"]
    return v


def variables_cibles(origine, efc_cibles):
    """Une ligne par cible : les variables de l'origine (une Series) + les variables propres à la cible."""
    efc_cibles = np.asarray(efc_cibles, dtype=float)
    X = pd.DataFrame([origine.to_numpy()] * len(efc_cibles), columns=origine.index)
    X["efc_cible"] = efc_cibles
    X["horizon"] = efc_cibles - origine["efc"]
    X["efc_depuis_cu"] = efc_cibles - origine["efc_last_cu"]
    X["baisse_si_pente_1"] = X["pente_cu_1"] * X["efc_depuis_cu"]
    X["jours_projetes"] = X["horizon"] / max(origine["efc_par_jour_recent"], 0.1)
    return X


# ---------------------------------------------------------------- entraînement uniquement

def construire_paires(df, pas_origine=8, pas_cible=8):
    """Reproduit le protocole du juge : une ligne par couple (origine, cible)."""
    morceaux = []
    for cid, g in df.sort_values(["cell_id", "point_index"]).groupby("cell_id", sort=False):
        efc = g["EFC"].to_numpy()
        soh = g["soh_pct"].to_numpy()
        soh_cu = g["soh_last_cu"].fillna(100.0).to_numpy()
        efc_cu = g["EFC_last_cu"].fillna(0.0).to_numpy()
        n = len(g)
        for o in range(0, n, pas_origine):
            cibles = np.arange(o + pas_cible, n, pas_cible)
            cibles = cibles[efc[cibles] > efc[o]]
            if len(cibles) == 0:
                continue
            morceaux.append(pd.DataFrame({
                "cell_id": cid, "domain_id": g["domain_id"].iloc[0], "i_origine": o, "i_cible": cibles,
                "efc_origine": efc[o], "efc_cible": efc[cibles],
                "soh_last_cu": soh_cu[o], "efc_last_cu": efc_cu[o], "soh_cible": soh[cibles],
            }))
    p = pd.concat(morceaux, ignore_index=True)
    p["horizon"] = p["efc_cible"] - p["efc_origine"]
    p["efc_depuis_cu"] = p["efc_cible"] - p["efc_last_cu"]
    p["baisse"] = p["soh_last_cu"] - p["soh_cible"]
    p["poids"] = 1.0 / p.groupby("cell_id")["cell_id"].transform("size")
    return p


def construire_variables(df):
    morceaux = []
    for cid, g in df.sort_values(["cell_id", "point_index"]).groupby("cell_id", sort=False):
        v = variables_cellule(g)
        v.insert(0, "i_origine", np.arange(len(g)))
        v.insert(0, "cell_id", cid)
        morceaux.append(v)
    return pd.concat(morceaux, ignore_index=True)


def ajouter_variables(paires, variables):
    X = paires.merge(variables.drop(columns=["soh_last_cu", "efc_last_cu"]), on=["cell_id", "i_origine"], how="left")
    X["baisse_si_pente_1"] = X["pente_cu_1"] * X["efc_depuis_cu"]
    X["jours_projetes"] = X["horizon"] / X["efc_par_jour_recent"].clip(lower=0.1)
    return X


def plafonner(X, n_max=4000, graine=0):
    alea = pd.Series(np.random.default_rng(graine).random(len(X)), index=X.index)
    ech = X[alea.groupby(X["cell_id"]).rank(method="first") <= n_max].copy()
    ech["poids"] = 1.0 / ech.groupby("cell_id")["cell_id"].transform("size")
    return ech


NON_VARIABLES = ["cell_id", "domain_id", "i_origine", "i_cible", "efc_origine", "soh_cible", "baisse", "poids"]


def jeu_entrainement(df):
    """Paires + variables, prêtes pour LightGBM. Renvoie (X, liste des variables)."""
    X = ajouter_variables(construire_paires(df), construire_variables(df))
    variables = [c for c in X.columns if c not in NON_VARIABLES]
    X[variables] = X[variables].astype("float32")
    return X, variables
