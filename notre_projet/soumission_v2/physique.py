"""Modèle hybride : loi physique de vieillissement + XGBoost qui corrige l'erreur de la physique.

Idée : une loi semi-empirique (connue de la littérature batteries) donne la tendance,
et XGBoost apprend seulement ce que la physique n'explique pas (le résidu).

Loi utilisée (perte de SoH entre le dernier check-up et la cible) :

    baisse = vitesse_cycles  * (EFC_cible^b  - EFC_cu^b)          usure par les cycles
           + vitesse_calend  * (√jours_cible - √jours_cu)         usure calendaire (croissance de la SEI)

    vitesse_cycles = k_cyc * [ Arrhenius_chaud(T) + k_froid * Arrhenius_froid(T) ] * exp(s * (SoC - 0.5)) * C_rate^r
    vitesse_calend = k_cal * Arrhenius_chaud(T) * exp(s_cal * (SoC - 0.5))

- Arrhenius_chaud(T) = exp(Ea/R * (1/Tref - 1/T)) : le chaud accélère les réactions parasites (SEI).
- Arrhenius_froid(T) = exp(Ea_froid/R * (1/T - 1/Tref)) : le froid favorise le dépôt de lithium (plating).
- SoC élevé et courant fort accélèrent l'usure.

Les paramètres (énergies d'activation, exposants...) sont appris sur les cellules d'entraînement :
ils ont un sens physique et se lisent directement.

Puis on « recale » la loi sur chaque cellule : on compare la perte observée jusqu'au dernier
check-up à celle que la loi prévoyait, et on corrige la vitesse par ce rapport.

Tout est calculé à partir des variables de l'origine (methode.py) : aucune information du futur.
"""
import numpy as np
import pandas as pd

R = 8.314          # constante des gaz parfaits, J/(mol·K)
T_REF = 298.15     # 25 °C

# Noms des paramètres de la loi, avec leur valeur de départ et leurs bornes
PARAMETRES = {
    #  nom            départ   min    max      signification
    "log_k_cyc":    (-3.0,   -15.0,   5.0),   # vitesse de base de l'usure par cycles
    "Ea_chaud":     (30.0,     0.0, 120.0),   # énergie d'activation côté chaud (kJ/mol)
    "log_k_froid":  (-1.0,   -10.0,  10.0),   # poids du mécanisme froid (plating)
    "Ea_froid":     (30.0,     0.0, 150.0),   # « énergie d'activation » côté froid (kJ/mol)
    "s_soc":        (1.0,     -5.0,  10.0),   # effet du SoC moyen sur l'usure par cycles
    "r_crate":      (0.5,     -1.0,   3.0),   # exposant du courant (C-rate)
    "b":            (0.8,      0.3,   1.5),   # exposant de la loi en EFC (1 = linéaire, 0.5 = racine)
    "log_k_cal":    (-1.0,   -15.0,   5.0),   # vitesse de base de l'usure calendaire
    "Ea_cal":       (30.0,     0.0, 120.0),   # énergie d'activation calendaire (kJ/mol)
    "s_cal":        (2.0,     -5.0,  10.0),   # effet du SoC sur l'usure calendaire
}
NOMS = list(PARAMETRES)


def _entrees(X):
    """Les grandeurs physiques nécessaires, à partir des variables de methode.py."""
    efc_par_jour = X["efc_par_jour_recent"].clip(lower=0.05).to_numpy()
    jours_origine = X["age"].to_numpy()
    # jours écoulés au dernier check-up et à la cible (on suppose le rythme d'usage récent constant)
    jours_cu = np.clip(jours_origine - X["efc_depuis_cu_origine"].to_numpy() / efc_par_jour, 0, None)
    jours_cible = jours_origine + X["horizon"].to_numpy() / efc_par_jour
    c_rate = X["c_rate_recent"].to_numpy()
    c_rate = np.where(np.isfinite(c_rate) & (c_rate > 0), c_rate, 0.5)
    return {
        "T": X["t_mean_recent"].to_numpy() + 273.15,
        "T_vie": X["t_mean_vie"].to_numpy() + 273.15,
        "soc": X["soc_mean_recent"].to_numpy(),
        "soc_vie": X["soc_mean_vie"].to_numpy(),
        "c_rate": np.clip(c_rate, 0.05, 10),
        "efc_cu": np.clip(X["efc_last_cu"].to_numpy(), 0, None),
        "efc_cible": np.clip(X["efc_cible"].to_numpy(), 0, None),
        "jours_cu": jours_cu,
        "jours_origine": jours_origine,
        "jours_cible": jours_cible,
    }


def _vitesses(p, T, soc, c_rate):
    """Vitesses d'usure (cycles, calendaire) pour des conditions données."""
    chaud = np.exp(p["Ea_chaud"] * 1000 / R * (1 / T_REF - 1 / T))
    froid = np.exp(p["Ea_froid"] * 1000 / R * (1 / T - 1 / T_REF))
    v_cyc = np.exp(p["log_k_cyc"]) * (chaud + np.exp(p["log_k_froid"]) * froid) \
        * np.exp(p["s_soc"] * (soc - 0.5)) * c_rate ** p["r_crate"]
    v_cal = np.exp(p["log_k_cal"]) * np.exp(p["Ea_cal"] * 1000 / R * (1 / T_REF - 1 / T)) \
        * np.exp(p["s_cal"] * (soc - 0.5))
    return v_cyc, v_cal


def _baisse(p, e, de_efc, a_efc, de_jours, a_jours, T, soc):
    v_cyc, v_cal = _vitesses(p, T, soc, e["c_rate"])
    return v_cyc * (a_efc ** p["b"] - de_efc ** p["b"]) \
        + v_cal * (np.sqrt(a_jours) - np.sqrt(de_jours))


class LoiPhysique:
    """Loi de vieillissement globale, apprise sur les cellules d'entraînement.

    predict(X) renvoie la baisse prévue entre le dernier check-up et la cible.
    Avec recalage=True, la vitesse est corrigée pour chaque cellule par le rapport
    (perte observée jusqu'au check-up) / (perte que la loi prévoyait).
    """

    def __init__(self, recalage=True, n_max=150_000, graine=0):
        self.recalage = recalage
        self.n_max = n_max
        self.graine = graine

    # ---- apprentissage
    def fit(self, X, y, sample_weight=None):
        from scipy.optimize import least_squares
        rng = np.random.default_rng(self.graine)
        idx = rng.choice(len(X), size=min(self.n_max, len(X)), replace=False)
        Xs = X.iloc[idx]
        e = _entrees(Xs)
        y = np.asarray(y, dtype=float)[idx]
        w = np.ones(len(idx)) if sample_weight is None else np.asarray(sample_weight, dtype=float)[idx]
        w = np.sqrt(w / w.mean())

        def residus(theta):
            p = dict(zip(NOMS, theta))
            return w * (self._prevoir(p, e) - y)

        depart = [PARAMETRES[n][0] for n in NOMS]
        bornes = ([PARAMETRES[n][1] for n in NOMS], [PARAMETRES[n][2] for n in NOMS])
        res = least_squares(residus, depart, bounds=bornes, loss="soft_l1", f_scale=2.0, max_nfev=300)
        self.params = dict(zip(NOMS, res.x))
        return self

    # ---- prédiction
    def _rapport(self, p, e):
        """Rapport perte observée / perte prévue par la loi, depuis le début jusqu'au dernier check-up."""
        prevue = _baisse(p, e, 0.0, e["efc_cu"], 0.0, e["jours_cu"], e["T_vie"], e["soc_vie"])
        observee = 100.0 - self._soh_cu
        # rétrécissement vers 1 quand il y a peu d'usure observée (rapport peu fiable)
        confiance = np.clip(e["efc_cu"] / 100.0, 0, 1)
        rapport = np.clip((observee + 0.5) / (prevue + 0.5), 0.2, 5.0)
        return 1.0 + confiance * (rapport - 1.0)

    def _prevoir(self, p, e):
        return _baisse(p, e, e["efc_cu"], e["efc_cible"], e["jours_cu"], e["jours_cible"], e["T"], e["soc"])

    def predict(self, X, recalage=None):
        recalage = self.recalage if recalage is None else recalage
        e = _entrees(X)
        baisse = self._prevoir(self.params, e)
        if recalage:
            self._soh_cu = X["soh_last_cu"].to_numpy()
            baisse = baisse * self._rapport(self.params, e)
        return np.clip(np.nan_to_num(baisse, nan=0.0, posinf=50, neginf=0), 0, 100)

    def tableau(self):
        """Les paramètres appris, lisibles."""
        sens = {n: PARAMETRES[n] for n in NOMS}
        return pd.DataFrame({"valeur": self.params}).assign(
            depart=[sens[n][0] for n in NOMS]).round(3)

    def facteur_temperature(self, temperatures_c):
        """Vitesse d'usure par cycles relative à 25 °C (SoC 0.5, C-rate 1), pour tracer la courbe en V."""
        T = np.asarray(temperatures_c, dtype=float) + 273.15
        v, _ = _vitesses(self.params, T, 0.5, 1.0)
        v_ref, _ = _vitesses(self.params, np.array([T_REF]), 0.5, 1.0)
        return v / v_ref


def variables_physiques(X, loi):
    """Ajoute à X les variables issues de la physique (pour XGBoost)."""
    X = X.copy()
    e = _entrees(X)
    X["phys_baisse"] = loi.predict(X, recalage=True)
    X["phys_baisse_brute"] = loi.predict(X, recalage=False)
    loi._soh_cu = X["soh_last_cu"].to_numpy()
    X["phys_rapport_cellule"] = loi._rapport(loi.params, e)
    v_cyc, v_cal = _vitesses(loi.params, e["T"], e["soc"], e["c_rate"])
    X["phys_vitesse_cycles"] = v_cyc
    X["phys_vitesse_calendaire"] = v_cal
    X["phys_arrhenius_chaud"] = np.exp(30_000 / R * (1 / T_REF - 1 / e["T"]))
    X["phys_arrhenius_froid"] = np.exp(30_000 / R * (1 / e["T"] - 1 / T_REF))
    # loi racine (SEI) recalée sur la cellule : 100 - a·√EFC passant par le dernier check-up
    a = (100 - X["soh_last_cu"]) / np.sqrt(e["efc_cu"].clip(1))
    X["phys_baisse_racine"] = np.where(e["efc_cu"] > 5, a * (np.sqrt(e["efc_cible"]) - np.sqrt(e["efc_cu"])), np.nan)
    X["phys_jours_racine"] = np.sqrt(e["jours_cible"]) - np.sqrt(e["jours_cu"])
    return X


VARIABLES_PHYSIQUES = ["phys_baisse", "phys_baisse_brute", "phys_rapport_cellule", "phys_vitesse_cycles",
                       "phys_vitesse_calendaire", "phys_arrhenius_chaud", "phys_arrhenius_froid",
                       "phys_baisse_racine", "phys_jours_racine"]


class ModeleXGB:
    """XGBoost avec la même interface que les autres modèles de l'équipe (fit / predict sur la baisse)."""

    def __init__(self, variables, n_arbres=1200, monotone=None, **reglages):
        self.variables = variables
        self.n_arbres = n_arbres
        self.params = dict(objective="reg:absoluteerror", eta=0.05, max_depth=7,
                           min_child_weight=5, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                           tree_method="hist", max_bin=127, nthread=8, seed=0, eval_metric="mae")
        if monotone:
            self.params["monotone_constraints"] = "(" + ",".join(str(monotone.get(v, 0)) for v in variables) + ")"
        self.params.update(reglages)

    def fit(self, X, y, sample_weight=None):
        import xgboost as xgb
        w = None if sample_weight is None else np.asarray(sample_weight) / np.mean(sample_weight)
        d = xgb.DMatrix(X[self.variables], label=y, weight=w)
        self.booster = xgb.train(self.params, d, self.n_arbres)
        return self

    def predict(self, X):
        import xgboost as xgb
        return self.booster.predict(xgb.DMatrix(X[self.variables]))


def importance_xgb(modele, n=20):
    """Importance par gain d'un ModeleXGB entraîné (en % du total), pour tracer."""
    gain = pd.Series(modele.booster.get_score(importance_type="total_gain"))
    return (100 * gain / gain.sum()).sort_values().tail(n)


class ModeleHybride:
    """Physique + XGBoost : XGBoost apprend le résidu (vraie baisse - baisse prévue par la physique).

    La loi physique est apprise sur les mêmes cellules d'entraînement que XGBoost.
    """

    def __init__(self, variables, n_arbres=1200, **reglages):
        self.variables = list(variables) + VARIABLES_PHYSIQUES
        self.n_arbres = n_arbres
        self.reglages = reglages

    def fit(self, X, y, sample_weight=None):
        self.loi = LoiPhysique().fit(X, y, sample_weight)
        Xp = variables_physiques(X, self.loi)
        residu = np.asarray(y) - Xp["phys_baisse"].to_numpy()
        self.xgb = ModeleXGB(self.variables, self.n_arbres, **self.reglages).fit(Xp, residu, sample_weight)
        return self

    def predict(self, X):
        Xp = variables_physiques(X, self.loi)
        return Xp["phys_baisse"].to_numpy() + self.xgb.predict(Xp)


class PhysiqueSeule:
    """La loi physique seule (avec recalage par cellule), pour mesurer ce qu'apporte XGBoost."""

    def __init__(self, recalage=True):
        self.recalage = recalage

    def fit(self, X, y, sample_weight=None):
        self.loi = LoiPhysique(recalage=self.recalage).fit(X, y, sample_weight)
        return self

    def predict(self, X):
        return self.loi.predict(X)
