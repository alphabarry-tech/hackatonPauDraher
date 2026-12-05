"""Met de côté des cellules entières pour le test local.

Lancer depuis la racine du projet :
    uv run python notre_projet/creer_split.py

Produit :
    notre_projet/cellules_test.json        liste des cellules de test (versionnée, la même pour toute l'équipe)
    notre_projet/validation/train_dev.parquet   les cellules d'entraînement (le seul fichier à utiliser pour apprendre)
    notre_projet/validation/test.parquet        les cellules de test (à ne JAMAIS utiliser pour apprendre)
    notre_projet/validation/schema.json         copie du schéma officiel (nécessaire au juge)
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
TRAIN = RACINE / "for_students" / "train.parquet"
SCHEMA = RACINE / "for_students" / "schema.json"
SORTIE = RACINE / "notre_projet" / "validation"
LISTE = RACINE / "notre_projet" / "cellules_test.json"

PART_TEST = 0.20   # environ 20 % des cellules de chaque domaine
GRAINE = 2026      # graine fixe : le tirage est toujours le même


def choisir_cellules_test(df):
    """Dans chaque domaine, trie les cellules par température moyenne, les coupe en
    tranches, et tire une cellule au hasard par tranche : le test couvre ainsi
    les cellules froides, tempérées et chaudes de chaque domaine."""
    rng = np.random.default_rng(GRAINE)
    resume = df.groupby("cell_id").agg(domaine=("domain_id", "first"), t_moy=("t_mean", "mean"))
    choisies = []
    for _, cellules in resume.groupby("domaine"):
        n_test = max(1, round(PART_TEST * len(cellules)))
        triees = cellules.sort_values("t_moy").index.to_numpy()
        for tranche in np.array_split(triees, n_test):
            choisies.append(str(rng.choice(tranche)))
    return sorted(choisies)


def main():
    df = pd.read_parquet(TRAIN)

    if LISTE.exists():   # si la liste existe déjà, on la réutilise pour ne jamais changer le test
        cellules_test = json.loads(LISTE.read_text(encoding="utf-8"))
        print(f"Liste existante réutilisée : {LISTE.name}")
    else:
        cellules_test = choisir_cellules_test(df)
        LISTE.write_text(json.dumps(cellules_test, indent=1), encoding="utf-8")
        print(f"Nouvelle liste créée : {LISTE.name}")

    est_test = df["cell_id"].isin(cellules_test)
    SORTIE.mkdir(parents=True, exist_ok=True)
    df[~est_test].to_parquet(SORTIE / "train_dev.parquet", index=False)
    df[est_test].to_parquet(SORTIE / "test.parquet", index=False)
    shutil.copy(SCHEMA, SORTIE / "schema.json")

    # Vérifications : aucune cellule des deux côtés, aucune ligne perdue
    assert not set(df[~est_test].cell_id) & set(df[est_test].cell_id)
    assert (~est_test).sum() + est_test.sum() == len(df)

    resume = df.groupby(["domain_id", est_test.rename("test")])["cell_id"].nunique().unstack()
    resume.columns = ["train_dev", "test"]
    resume.index = resume.index.str[7:11]
    print(resume)
    print(f"Lignes : train_dev = {(~est_test).sum()}, test = {est_test.sum()}")


if __name__ == "__main__":
    main()
