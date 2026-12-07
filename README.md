# Prédire le vieillissement de batteries lithium-ion : Data Challenge IA PAU 2026, sujet Daher

À partir du début de la vie d'une cellule de batterie, nous prévoyons son **état de santé (SoH)** futur à plusieurs horizons, exprimés en **EFC** (cycles complets équivalents). Notre modèle combine du gradient boosting (LightGBM) et une **loi physique de vieillissement** construite à partir de la littérature.

| | MAE macro cellule (points de SoH) |
|---|---|
| **Test à l'aveugle des organisateurs** | **2,097** |
| Notre test local (26 cellules jamais vues) | 2,97 |
| Référence `mean_rate` fournie | 28,46 |
| Persistance (le SoH ne bouge plus) | 11,12 |

Meilleur score MAE du challenge (Université de Pau, 4–6 décembre 2026).

![Interface de démonstration : prévision du SoH d'une cellule de test](docs/interface.png)

## Le problème

- **Données :** 131 courbes de vieillissement, une par cellule, avec environ une ligne par EFC et 27 variables résumées par Daher : température, courant, SoC, tension, repos, et le SoH mesuré au dernier check-up.
- **Tâche :** à une origine donnée, le modèle reçoit l'historique de la cellule et une liste d'EFC cibles. Il renvoie le SoH prévu pour chacune.
- **Score :** MAE calculée par cellule, puis moyennée sur les cellules.
- **Difficulté :** trois corpus très déséquilibrés (115, 6 et 10 cellules), dont l'identité n'est pas fournie au moment de la prédiction. Le SoH n'est mesuré qu'aux check-ups, qui sont espacés.

## Notre approche

1. **Un jeu de paires (origine, cible).** On reproduit le protocole du juge : une origine toutes les 8 lignes et des cibles toutes les 8 lignes après elle. Cela donne environ 1,65 million de paires. On en garde au plus 4 000 par cellule, avec un poids de 1/n, pour que chaque cellule compte autant.
2. **Prédire une baisse, pas un SoH.** Le modèle apprend la **baisse de SoH depuis le dernier check-up connu**. Le SoH prédit vaut `SoH du dernier check-up − baisse`. La baisse est rendue croissante avec l'horizon : le SoH prédit ne remonte jamais.
3. **42 variables calculées uniquement sur l'historique reçu :**
   - l'état au dernier check-up ;
   - les pentes de dégradation entre check-ups ;
   - les conditions d'usage moyennes, récentes (32 dernières lignes) et extrêmes ;
   - l'horizon et une projection de la tendance.
4. **La moyenne de trois modèles :**

   | Modèle | Rôle |
   |---|---|
   | LightGBM Huber | perte robuste, contraintes de monotonie sur l'horizon |
   | LightGBM L1 | même perte que le score (erreur absolue) |
   | Hybride | loi physique + LightGBM qui corrige son erreur |

5. **La loi physique de l'hybride** :

   `baisse = v_cyc · (EFC_cible^b − EFC^b) + v_cal · (√jours_cible − √jours)`

   - Les vitesses dépendent de la température (deux termes d'Arrhenius, chaud et froid), du courant et du SoC.
   - Ses 10 paramètres sont ajustés sur les données, puis recalés sur chaque cellule à partir de ses check-ups.

## Résultats de validation

Les modèles sont choisis en validation croisée à 5 plis, par **cellules entières**, sur 105 cellules. On garde 26 cellules de côté (20 % de chaque corpus) pour vérifier chaque version.

| Modèle | Validation croisée 5 plis | Test local, 26 cellules |
|---|---|---|
| v1 : LightGBM Huber | 2,88 | 3,28 |
| v2 : moyenne Huber + L1 | 2,74 | 3,01 |
| **Final : Huber + L1 + hybride** | **2,70** | **2,97** |
| Essai MLP (non soumis) | — | 2,69 |

L'essai MLP a été mesuré directement sur le test local, sans validation croisée : il n'est donc pas comparable aux autres lignes.

- **Coût :** environ 4 minutes d'entraînement sur un portable sans carte graphique (≈ 1,6 Wh).
- **Vitesse :** environ 0,07 s par courbe à prédire.

## Équipe

| Membre | Contribution principale |
|---|---|
| Fatoumata Sall | loi physique de vieillissement et modèle hybride physique + XGBoost |
| Alioune Diallo | v2 : moyenne LightGBM Huber + L1 |
| Zyy Sadio | essai réseau de neurones (MLPRegressor) |
| Alpha Barry | exploration des données, LightGBM v1, modèle final, interface |

## Organisation du dépôt

```
├── for_students/              Fichiers des organisateurs : données, juge, références
├── notre_projet/
│   ├── notebooks/
│   │   ├── exploration.ipynb              exploration des données et démarche complète
│   │   ├── ameliorations.ipynb            pistes d'amélioration testées en validation croisée
│   │   ├── hybride_physique_xgboost.ipynb loi physique + XGBoost
│   │   ├── essai_v2.ipynb                 moyenne LightGBM Huber + L1
│   │   ├── mlp_regressor.ipynb            essai réseau de neurones
│   │   └── physique.py, utils.py          code partagé
│   ├── soumission_v2/         Soumission finale, autonome (voir son README)
│   ├── soumission/            Soumission v1 (LightGBM Huber seul)
│   ├── interface/             Démo web hors ligne (index.html)
│   ├── validation/            Découpage train_dev / test, par cellules entières
│   ├── creer_split.py         Crée ce découpage
│   ├── construire_v2.py       Entraîne et note la soumission finale
│   └── tester_cas_limites.py  Teste la soumission sur des cas limites
├── docs/                      Images du README
└── pyproject.toml, uv.lock    Environnement Python (uv)
```

## Reproduire

```bash
uv sync && source .venv/bin/activate

# Évaluer la soumission finale sur les 26 cellules de test, avec le juge officiel
python for_students/evaluate_future_soh.py --data-dir notre_projet/validation \
    -- python for_students/evaluate_future_soh.py --worker notre_projet/soumission_v2/submission.py

# Réentraîner la soumission finale sur les 131 cellules (supprimer d'abord soumission_v2/)
python notre_projet/construire_v2.py --composants huber,l1,hyb_huber --phase final

# Démo : ouvrir notre_projet/interface/index.html dans un navigateur (aucun serveur nécessaire)
# Pour régénérer ses données :
cd notre_projet && python interface/preparer_donnees.py
```

Attention : la soumission finale a été entraînée sur les 131 cellules, test local compris. Le juge lancé avec la première commande donne donc un score optimiste. Le score honnête de 2,97 vient de `construire_v2.py --phase test`.

## Limites et pistes

- **Le froid et les courants forts** sont les cas où l'erreur est la plus grande (risque de dépôt de lithium). Des chutes brutales peuvent survenir entre deux check-ups.
- **Les petits corpus** (6 et 10 cellules) restent moins bien prédits que le grand.
- **La sobriété en données** est la piste que nous n'avons pas explorée : atteindre la même erreur avec moins de cellules d'entraînement. Prochaine étape : tracer la MAE en fonction du nombre de cellules d'entraînement (25 %, 50 %, 75 %).

## Références de la loi physique

- J. Wang et al., *Cycle-life model for graphite-LiFePO4 cells*, Journal of Power Sources, 2011.
- M. Broussely et al., *Aging mechanism in Li ion cells and calendar life predictions*, Journal of Power Sources, 2001.
- T. Waldmann et al., *Temperature dependent ageing mechanisms in Lithium-ion batteries – A Post-Mortem study*, Journal of Power Sources, 2014.
- J. Schmalstieg et al., *A holistic aging model for Li(NiMnCo)O2 based 18650 lithium-ion batteries*, Journal of Power Sources, 2014.
- K. Smith et al., *Life prediction model for grid-connected Li-ion battery energy storage system*, NREL, 2017.

La formule est notre construction à partir de ces briques : loi en puissance des EFC, racine du temps pour le calendaire, et deux régimes de température de part et d'autre de 25 °C.

## Données

Les données et les scripts de `for_students/` sont fournis par les organisateurs du challenge (Daher et l'Université de Pau et des Pays de l'Adour). Elles sont issues de corpus de recherche universitaires.
