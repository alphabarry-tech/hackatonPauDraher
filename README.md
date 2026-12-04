# Data Challenge IA PAU 2026 — Sujet Daher

Prédiction du vieillissement de batteries lithium-ion pour l'aviation : à partir du début de la vie d'une cellule, prévoir son **état de santé (SoH)** futur à plusieurs horizons, exprimés en **EFC** (cycles complets équivalents).

## Le problème en bref

- **Données :** 131 courbes de vieillissement (une par cellule), une ligne par EFC environ, 27 variables résumées par les ingénieurs de Daher.
- **Tâche évaluée :** à chaque origine de prévision, le modèle reçoit l'historique de la cellule jusqu'à cette ligne et une liste d'EFC cibles. Il renvoie le SoH prévu (en %) pour chacune.
- **Score :** MAE du SoH futur, moyennée par cellule puis sur les cellules (`MAE macro cellule`, en points de %). Plus bas = mieux.
- **Protocole du serveur :** une origine toutes les 8 lignes dès la première ligne, des cibles toutes les 8 lignes jusqu'à la fin de la courbe.
- **Trois corpus** (`domain_id`) très déséquilibrés : 115, 6 et 10 cellules. `domain_id` n'est pas fourni au moment de la prédiction.

Détails complets : [`for_students/DOCUMENTATION_ETUDIANTS_v2.md`](for_students/DOCUMENTATION_ETUDIANTS_v2.md).

## Organisation du dépôt

```
hackatonIAPAU/
├── for_students/            Fichiers des organisateurs (ne pas modifier)
│   ├── train.parquet        Données d'entraînement, avec la cible soh_pct
│   ├── schema.json          Liste officielle des variables et de la cible
│   ├── evaluate_future_soh.py   Le juge : calcule le score d'un modèle
│   ├── evaluate_submissions.py  Installe et évalue plusieurs soumissions
│   ├── train_mean_rate.py   Référence 1 : taux de dégradation moyen
│   ├── train_gru_simple.py  Référence 2 : petit réseau GRU
│   └── submissions/         Exemples de dossiers de soumission valides
├── notre_projet/            Notre travail
│   ├── notebooks/           Exploration, analyses, graphiques
│   ├── validation/          Notre test.parquet fabriqué + schema.json (non versionné)
│   └── soumission/          Le dossier à envoyer au serveur
├── pyproject.toml, uv.lock  Environnement Python (uv)
└── *.pdf                    Sujets et fiche équipe
```

## Installation

```bash
uv sync                      # crée .venv et installe les dépendances figées dans uv.lock
source .venv/bin/activate
python -c "import pandas as pd; print(pd.read_parquet('for_students/train.parquet').shape)"
# attendu : (148218, 31)
```

## Entraînement et soumission

- **Entraînement** (sur notre machine) : lit `train.parquet`, apprend, écrit les poids dans `notre_projet/soumission/`.
- **Soumission** (sur le serveur) : le dossier `notre_projet/soumission/` doit contenir à sa racine :
  - `submission.py` avec `load_model()` et `predict(model, history_df, target_efc)` ;
  - `requirements.txt` (dépendances d'inférence uniquement, paquets binaires) ;
  - les fichiers de poids, chargés depuis le dossier de `submission.py`.

Le dossier de soumission doit fonctionner seul, sans dépendre de `for_students/`.

## Validation locale

Le juge officiel a besoin d'un `test.parquet`. On le fabrique en réservant des **cellules entières** du train (jamais des lignes au hasard), on entraîne sans elles, puis :

```bash
python for_students/evaluate_future_soh.py --data-dir notre_projet/validation \
    -- python for_students/evaluate_future_soh.py --worker notre_projet/soumission/submission.py
```

Pour tester le transfert vers un corpus inédit, on réserve un `domain_id` entier.

## Références à battre

| Modèle | Principe | Score local |
|---|---|---|
| `mean_rate` | Une pente moyenne unique, depuis le dernier check-up | à mesurer |
| `gru_simple` | GRU sur les 32 dernières lignes, SoH absolu | à mesurer |

## Calendrier

| Échéance | Quoi |
|---|---|
| Samedi 20h | 1er créneau de soumission (un modèle) |
| Dimanche 9h | 2e créneau de soumission (un modèle) |
| Dimanche 12h | Code final + note de soumission |
| Dimanche 15h | Soutenance |

Modalités d'envoi : voir la documentation des organisateurs.

## Règles de l'équipe

- Ne pas modifier `for_students/`.
- Ne jamais versionner de nouvelles données (`*.parquet` dans `notre_projet/validation/`).
- Valider par cellule ou par domaine, jamais par ligne.
- Tout calcul de variable doit être identique à l'entraînement et dans `submission.py`.
