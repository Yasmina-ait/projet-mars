# Détection de volcans sur Mars

Le projet classe des images de Mars à partir de leurs descripteurs HOG. La classe 1 correspond à une image sans volcan et la classe 2 à une image avec au moins un volcan.

## Fichiers

- `data/mars_train.csv` contient les 1 680 images étiquetées sous forme de descripteurs.
- `data/mars_unknown.csv` contient les 420 images à classer.
- `src/analyse.ipynb` contient l’analyse, les essais, la validation et la prédiction.
- `prediction.csv` contient une classe par ligne, sans en-tête.
- `notes.txt` garde la trace des essais.
- `output/resultats.json` contient les mesures utilisées dans le rapport.
- `output/pdf/rapport.pdf` est le compte rendu.

Les cours et le sujet peuvent être conservés localement dans `cours_classe/` et `sujet_projet.pdf`. Ils sont exclus du suivi Git pour éviter de republier les supports de cours.

## Installation

Utiliser Python 3.12 dans un environnement dédié, puis installer les dépendances.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m jupyterlab
```

Ouvrir `src/analyse.ipynb` et lancer toutes les cellules dans l’ordre. Les essais et la recherche de paramètres peuvent prendre du temps. Le notebook met à jour les notes, les résultats et le CSV final.

## Rapport

Le script `rapport/generer_rapport.py` crée une version HTML du rapport à partir de `output/resultats.json`. Le PDF peut être imprimé depuis un navigateur ou généré avec Chrome si celui-ci est installé.

```powershell
.venv/Scripts/python rapport/generer_rapport.py
```
