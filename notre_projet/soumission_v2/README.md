# Soumission Daher v2 : prédiction du SoH futur

**Méthode :** trois modèles prédisent la **baisse de SoH depuis le dernier check-up connu** à l'origine. On fait la moyenne des trois baisses, puis on la rend croissante avec la cible (le SoH prédit ne remonte jamais). Le SoH prédit vaut `soh_last_cu` − baisse.

| Modèle | Rôle |
|---|---|
| LightGBM Huber (`huber.txt`) | 42 variables, contraintes de monotonie |
| LightGBM L1 (`l1.txt`) | mêmes variables, perte absolue (celle du score) |
| Hybride (`hyb_huber.txt`) | loi physique de vieillissement (10 paramètres, recalée sur chaque cellule) + LightGBM Huber qui corrige son erreur, avec 4 variables de dépôt de lithium et 9 sorties de la loi |

La loi physique : baisse = v_cyc · (EFC_cible^b − EFC^b) + v_cal · (√jours_cible − √jours). Les vitesses dépendent de la température (deux termes d'Arrhenius, chaud et froid), du courant et du SoC. Ses paramètres sont dans `config.json`.

Toutes les variables sont calculées uniquement sur l'historique reçu.

## Fichiers

| Fichier | Rôle |
|---|---|
| `submission.py` | `load_model()` et `predict(model, history_df, target_efc)` |
| `methode.py` | Calcul des variables, identique à l'entraînement |
| `physique.py` | Loi physique de l'hybride |
| `config.json` | Liste des modèles et paramètres de la loi |
| `huber.txt`, `l1.txt`, `hyb_huber.txt` | Modèles entraînés sur les 131 cellules de `train.parquet` |
| `requirements.txt` | Dépendances d'inférence |

Si une cellule n'a encore aucun check-up, on part de 100 % à 0 EFC.

## Validation locale

Choix du modèle en validation croisée 5 plis par cellules entières, sur 105 cellules. Puis une seule évaluation avec `evaluate_future_soh.py` sur 26 cellules mises de côté (20 % de chaque type).

| Modèle | Validation croisée 5 plis | Test, 26 cellules |
|---|---|---|
| `mean_rate` | | 28,46 |
| Persistance | | 11,12 |
| v1 : LightGBM Huber | 2,88 | 3,28 |
| v2 : moyenne Huber + L1 | 2,74 | 3,01 |
| **Ce modèle : Huber + L1 + hybride** | **2,70** | **2,97** |

## Réentraîner

Depuis la racine du dépôt :

```bash
python notre_projet/construire_v2.py --composants huber,l1,hyb_huber --phase final
```

Il recrée ce dossier à partir de `train.parquet` (supprimer l'ancien d'abord), puis le fait noter par le juge. Environ 4 minutes d'entraînement sur un portable, sans carte graphique.
