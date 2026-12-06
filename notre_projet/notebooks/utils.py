"""Outils pour tester rapidement un nouveau modèle dans un notebook.

Le calcul des variables vient de ../soumission/methode.py, le même fichier que la soumission :
un modèle testé ici voit exactement les mêmes variables que sur le serveur.

Utilisation type, dans un nouveau notebook de ce dossier :

    from utils import *

    X_ent, X_test, VARIABLES = preparer_jeux()          # environ 30 s

    # 1. Un modèle = une fonction qui renvoie un objet neuf avec fit(X, y, sample_weight) et predict(X).
    #    Il prédit la BAISSE ; les outils reconstruisent le SoH (soh_last_cu - baisse).
    fabrique = lambda: ModeleLGBM(VARIABLES)

    # 2. Le comparer en validation croisée (cellules de train_dev uniquement, le test n'est pas touché)
    cv = validation_croisee(fabrique, X_ent, VARIABLES)

    # 3. Une fois le modèle choisi : score final sur les 26 cellules de test
    soh = entrainer_et_predire(fabrique, X_ent, X_test, VARIABLES)
    tableau_scores({"Mon modèle": soh, **references(X_test)}, X_test)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DOSSIER = Path(__file__).resolve().parent
PROJET = DOSSIER.parent
sys.path.insert(0, str(PROJET / "soumission"))

from methode import (  # noqa: E402  (le calcul des variables : une seule source)
    MONOTONES, N_ARBRES, PARAMS, NON_VARIABLES,
    construire_paires, construire_variables, ajouter_variables, plafonner, jeu_entrainement,
    variables_cellule, variables_cibles,
)

COULEURS_DOMAINES = {"b346": "tab:blue", "d18b": "tab:orange", "e304": "tab:green"}


def charger_donnees():
    """Renvoie (df_train, df_test) : 105 cellules pour apprendre, 26 cellules mises de côté."""
    df_train = pd.read_parquet(PROJET / "validation" / "train_dev.parquet")
    df_test = pd.read_parquet(PROJET / "validation" / "test.parquet")
    return df_train, df_test


def preparer_jeux(n_max_par_cellule=4000, test_complet=True):
    """Construit les paires + variables.

    Renvoie (X_ent, X_test, VARIABLES) :
    - X_ent : paires d'entraînement, au plus n_max_par_cellule par cellule (poids recalculés) ;
    - X_test : paires de test ; toutes (score exact, comme le juge) ou plafonnées (plus rapide) ;
    - VARIABLES : les noms des colonnes que le modèle a le droit de voir.
    """
    debut = time.time()
    df_train, df_test = charger_donnees()
    X_train, variables = jeu_entrainement(df_train)
    X_ent = plafonner(X_train, n_max_par_cellule)
    del X_train
    X_test, _ = jeu_entrainement(df_test)
    if not test_complet:
        X_test = plafonner(X_test, n_max_par_cellule)
    print(f"X_ent : {len(X_ent):,} paires ({X_ent['cell_id'].nunique()} cellules) | "
          f"X_test : {len(X_test):,} paires ({X_test['cell_id'].nunique()} cellules) | "
          f"{len(variables)} variables | {time.time() - debut:.0f} s")
    return X_ent, X_test, variables



def nom_court(domaine):
    return domaine[7:11]


def mae_macro(X, soh_predit):
    """Score du juge : erreur absolue moyenne par cellule, puis moyenne sur les cellules.
    Renvoie (score global, score par domaine)."""
    soh_predit = pd.Series(np.asarray(soh_predit, dtype=float), index=X.index)
    par_cellule = (X["soh_cible"] - soh_predit).abs().groupby(X["cell_id"]).mean()
    domaine = X.groupby("cell_id")["domain_id"].first()
    return par_cellule.mean(), par_cellule.groupby(domaine).mean()


def tableau_scores(predictions, X):
    """predictions = {nom: SoH prédit}. Une ligne par modèle, triée du meilleur au moins bon."""
    lignes = {}
    for nom, soh in predictions.items():
        score, par_domaine = mae_macro(X, soh)
        lignes[nom] = {"MAE macro": score, **par_domaine.rename(nom_court).to_dict()}
    return pd.DataFrame(lignes).T.sort_values("MAE macro").round(3)


def soh_depuis_baisse(X, baisse):
    """SoH prédit = dernier check-up connu - baisse prédite (ramenée à 0 si négative)."""
    return X["soh_last_cu"].to_numpy() - np.clip(np.asarray(baisse, dtype=float), 0, None)



def taux_mean_rate(df_train):
    """Le taux unique de la référence officielle, appris comme dans train_mean_rate.py."""
    taux = []
    for _, c in df_train.sort_values(["cell_id", "point_index"]).groupby("cell_id", sort=False):
        dx = np.diff(c["EFC"].to_numpy(dtype=float))
        dy = np.diff(c["soh_pct"].to_numpy(dtype=float))
        taux.append(np.mean(-dy[dx > 0] / dx[dx > 0]))
    return float(np.mean(taux))


def references(X, taux=0.08138605):
    """SoH prédits par les trois références (taux de mean_rate appris sur train_dev)."""
    return {
        "Persistance": X["soh_last_cu"].to_numpy(),
        "Pente des check-ups": soh_depuis_baisse(X, X["baisse_si_pente_1"].fillna(0)),
        "mean_rate": X["soh_last_cu"].to_numpy() - taux * X["efc_depuis_cu"].to_numpy(),
    }



class ModeleLGBM:
    """Notre LightGBM actuel, avec la même interface que scikit-learn (fit / predict).
    Tous les réglages peuvent être changés : ModeleLGBM(VARIABLES, n_arbres=500, num_leaves=63).
    monotones={"nouvelle_variable": 1} ajoute des contraintes à celles de methode.py."""

    def __init__(self, variables, n_arbres=N_ARBRES, monotone=True, monotones=None, **reglages):
        self.variables = variables
        self.n_arbres = n_arbres
        self.params = {**PARAMS, "num_threads": 8, **reglages}
        if monotone:
            contraintes = {**MONOTONES, **(monotones or {})}
            self.params["monotone_constraints"] = [contraintes.get(v, 0) for v in variables]
            self.params.setdefault("monotone_constraints_method", "basic")

    def fit(self, X, y, sample_weight=None):
        import lightgbm as lgb
        self.booster = lgb.train(self.params, lgb.Dataset(X, y, weight=sample_weight), self.n_arbres)
        return self

    def predict(self, X):
        return self.booster.predict(X)


class Moyenne:
    """Moyenne de plusieurs modèles (par exemple le même LightGBM avec des graines différentes)."""

    def __init__(self, fabriques):
        self.fabriques = fabriques

    def fit(self, X, y, sample_weight=None):
        self.modeles = [f().fit(X, y, sample_weight=sample_weight) for f in self.fabriques]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.modeles], axis=0)


def entrainer_et_predire(fabrique, X_ent, X_eval, variables):
    """Entraîne un modèle neuf sur X_ent (cible : baisse, pondérée) et renvoie le SoH prédit sur X_eval."""
    modele = fabrique()
    modele.fit(X_ent[variables], X_ent["baisse"].to_numpy(), sample_weight=X_ent["poids"].to_numpy())
    return soh_depuis_baisse(X_eval, modele.predict(X_eval[variables]))



def plis_par_cellule(X, n_plis=5, graine=0):
    """Attribue un pli à chaque cellule, en répartissant chaque domaine sur tous les plis."""
    rng = np.random.default_rng(graine)
    pli = {}
    for _, cellules in X.groupby("domain_id")["cell_id"].unique().items():
        cellules = rng.permutation(cellules)
        decalage = rng.integers(n_plis)          # pour ne pas toujours remplir le pli 0 en premier
        for i, c in enumerate(cellules):
            pli[c] = (i + decalage) % n_plis
    return X["cell_id"].map(pli).to_numpy()


def biais_macro(X, soh_predit):
    """Biais du juge : (SoH prédit - vrai SoH) moyen par cellule, puis moyenne sur les cellules.
    Positif = le modèle est trop optimiste (il sous-estime la baisse)."""
    ecart = pd.Series(np.asarray(soh_predit, dtype=float), index=X.index) - X["soh_cible"]
    return ecart.groupby(X["cell_id"]).mean().mean()


def validation_croisee(fabrique, X, variables, n_plis=5, graine=0, nom="modèle"):
    """Validation croisée par cellules entières sur X (normalement X_ent : jamais le test).
    Renvoie un tableau : score de chaque pli, puis la moyenne et l'écart-type.
    Les SoH prédits hors pli (chaque paire prédite par le modèle qui ne l'a pas vue)
    sont gardés dans res.attrs["soh_hors_pli"], pour les analyser ensuite."""
    plis = plis_par_cellule(X, n_plis, graine)
    hors_pli = np.full(len(X), np.nan)
    lignes = []
    for k in range(n_plis):
        debut = time.time()
        ent, val = X[plis != k], X[plis == k]
        soh = entrainer_et_predire(fabrique, ent, val, variables)
        hors_pli[plis == k] = soh
        score, par_domaine = mae_macro(val, soh)
        lignes.append({"pli": k + 1, "MAE macro": score, "biais": biais_macro(val, soh),
                       **par_domaine.rename(nom_court).to_dict(),
                       "cellules": val["cell_id"].nunique(), "secondes": round(time.time() - debut)})
        print(f"  {nom} · pli {k + 1}/{n_plis} : {score:.3f}  ({lignes[-1]['secondes']} s)")
    res = pd.DataFrame(lignes).set_index("pli")
    res.loc["moyenne"] = res.mean()
    res.loc["écart-type"] = res.iloc[:n_plis].std()
    print(f"  {nom} · moyenne : {res.loc['moyenne', 'MAE macro']:.3f} ± {res.loc['écart-type', 'MAE macro']:.3f}")
    res = res.round(3)
    res.attrs["soh_hors_pli"] = hors_pli
    return res


def comparer(fabriques, X, variables, n_plis=5, graine=0, predictions=None):
    """fabriques = {nom: fabrique}. Même découpage pour tous les modèles : comparaison équitable.
    Renvoie un tableau résumé (une ligne par modèle) trié du meilleur au moins bon.
    Si on passe un dictionnaire predictions={}, il est rempli avec {nom: SoH prédits hors pli}."""
    resume = {}
    for nom, fabrique in fabriques.items():
        res = validation_croisee(fabrique, X, variables, n_plis, graine, nom=nom)
        if predictions is not None:
            predictions[nom] = res.attrs["soh_hors_pli"]
        resume[nom] = {"MAE macro (moyenne)": res.loc["moyenne", "MAE macro"],
                       "écart-type": res.loc["écart-type", "MAE macro"],
                       "biais": res.loc["moyenne", "biais"],
                       **{d: res.loc["moyenne", d] for d in COULEURS_DOMAINES if d in res.columns}}
    return pd.DataFrame(resume).T.sort_values("MAE macro (moyenne)")


def tableau_horizon(predictions, X, bornes=(0, 100, 250, 500, 1000, 2000, 6000)):
    """Erreur et biais (comme le juge : par cellule puis moyenne) par tranche d'horizon,
    avec la part du score que pèse chaque tranche."""
    tranche = pd.cut(X["horizon"], list(bornes))
    part = X.groupby(tranche, observed=True)["poids"].sum() / X["poids"].sum()
    res = pd.DataFrame({"part du score (%)": 100 * part,
                        "cellules": X.groupby(tranche, observed=True)["cell_id"].nunique()})
    for nom, soh in predictions.items():
        ecart = pd.Series(np.asarray(soh, dtype=float), index=X.index) - X["soh_cible"]
        par = lambda s: s.groupby([tranche, X["cell_id"]], observed=True).mean().groupby(level=0, observed=True).mean()
        res[f"{nom} · erreur"] = par(ecart.abs())
        res[f"{nom} · biais"] = par(ecart)
    return res.round(2)


def domaine_inconnu(fabrique, X_ent, X_test, variables):
    """Pour chaque domaine : entraîne sans lui, évalue sur toutes ses cellules (train_dev + test)."""
    X_tout = pd.concat([X_ent, plafonner(X_test)], ignore_index=True)
    lignes = {}
    for dom in sorted(X_tout["domain_id"].unique()):
        cible = X_tout[X_tout["domain_id"] == dom]
        soh = entrainer_et_predire(fabrique, X_ent[X_ent["domain_id"] != dom], cible, variables)
        lignes[nom_court(dom)] = {"cellules": cible["cell_id"].nunique(),
                                  "Persistance": mae_macro(cible, cible["soh_last_cu"])[0],
                                  "Modèle sans ce domaine": mae_macro(cible, soh)[0]}
    return pd.DataFrame(lignes).T.round(3)



def tracer_erreur_horizon(predictions, X, pas=250, ax=None):
    """Erreur (comme le juge : par cellule puis moyenne) selon l'horizon, pour chaque modèle."""
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 4.5), layout="constrained")
    tranches = pd.cut(X["horizon"], np.arange(0, X["horizon"].max() + pas, pas))
    for nom, soh in predictions.items():
        erreur = (X["soh_cible"] - np.asarray(soh)).abs()
        par_t = erreur.groupby([tranches, X["cell_id"]], observed=True).mean().groupby(level=0, observed=True).mean()
        ax.plot([t.mid for t in par_t.index], par_t.values, "o-", label=nom)
    ax.set(xlabel="Horizon (EFC)", ylabel="Erreur absolue moyenne (points)", title="Erreur selon l'horizon")
    ax.grid(alpha=0.3)
    ax.legend()
    return ax


def tracer_courbes(soh_predit, X, df, cellules=None, parts=(0.1, 0.4, 0.7)):
    """Vraie courbe + prédictions depuis plusieurs origines, pour quelques cellules
    (par défaut la plus longue de chaque domaine). df = le DataFrame brut contenant ces cellules."""
    X = X.assign(soh_predit=np.asarray(soh_predit))
    if cellules is None:
        cellules = X.groupby("domain_id")["cell_id"].agg(lambda s: s.value_counts().index[0]).tolist()
    fig, axes = plt.subplots(1, len(cellules), figsize=(5.8 * len(cellules), 4.6), layout="constrained", squeeze=False)
    for ax, cid in zip(axes[0], cellules):
        vraie = df[df["cell_id"] == cid].sort_values("point_index")
        ax.plot(vraie["EFC"], vraie["soh_pct"], color="lightgrey", lw=3, label="Vrai SoH")
        p_c = X[X["cell_id"] == cid]
        origines = np.sort(p_c["i_origine"].unique())
        for part in parts:
            p_o = p_c[p_c["i_origine"] == origines[int(part * (len(origines) - 1))]]
            ax.plot(p_o["efc_cible"], p_o["soh_predit"], lw=1.8, label=f"depuis {p_o['efc_origine'].iloc[0]:.0f} EFC")
            ax.scatter([p_o["efc_last_cu"].iloc[0]], [p_o["soh_last_cu"].iloc[0]], color="black", s=25, zorder=4)
        erreur = (p_c["soh_cible"] - p_c["soh_predit"]).abs().mean()
        ax.set(xlabel="EFC", ylabel="SoH (%)", title=f"{nom_court(p_c['domain_id'].iloc[0])} · erreur {erreur:.2f} pts")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    return fig


def tracer_importance(modele, variables, n=20):
    """Importance par gain d'un ModeleLGBM entraîné (en % du total)."""
    imp = pd.Series(modele.booster.feature_importance("gain"), index=variables)
    imp = (100 * imp / imp.sum()).sort_values().tail(n)
    _, ax = plt.subplots(figsize=(9, 0.3 * n + 1), layout="constrained")
    ax.barh(imp.index, imp.values)
    ax.set(xlabel="Part de l'amélioration apportée (%)", title=f"Les {n} variables les plus utiles")
    ax.grid(alpha=0.3, axis="x")
    return ax
