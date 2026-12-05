# Soumission Daher : prédiction du SoH futur

**Méthode :** un modèle LightGBM prédit la **baisse de SoH depuis le dernier check-up connu** à l'origine. Le SoH prédit vaut `soh_last_cu` − baisse prédite.
- Les 42 variables sont calculées uniquement sur l'historique reçu : pente passée des check-ups, conditions d'usage récentes et sur toute la vie, rythme d'usage, stress cumulés, capacité estimée.
- Des contraintes de monotonie garantissent que la baisse prédite ne diminue pas quand on prédit plus loin.

## Fichiers

| Fichier | Rôle |
|---|---|
| `submission.py` | `load_model()` et `predict(model, history_df, target_efc)` |
| `methode.py` | Calcul des variables, identique à l'entraînement |
| `modele.txt` | Modèle LightGBM entraîné sur les 131 cellules de `train.parquet` |
| `requirements.txt` | Dépendances d'inférence |

Si une cellule n'a encore aucun check-up, on part de 100 % à 0 EFC.

## Validation locale

Le modèle est entraîné sur 105 cellules, puis évalué avec `evaluate_future_soh.py` sur 26 cellules mises de côté (cellules entières).

| Modèle | MAE macro cellule |
|---|---|
| `mean_rate` | 28,46 |
| Persistance | 11,12 |
| **Ce modèle** | **3,28** |

## Réentraîner

Le script `entrainer.py` est dans le dépôt de l'équipe, à côté de ce dossier :

```bash
python entrainer.py
```

Il réécrit `modele.txt` à partir de `train.parquet`.
