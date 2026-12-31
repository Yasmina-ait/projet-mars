"""Produit le rapport à partir des résultats enregistrés par le notebook."""

import html
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "output"
DONNEES = json.loads((SORTIE / "resultats.json").read_text(encoding="utf-8"))


def echapper(valeur):
    return html.escape(str(valeur))


def pourcentage(valeur):
    return f"{100 * valeur:.2f} %".replace(".", ",")


def tableau_resultats():
    scores = DONNEES["scores"]
    noms = sorted(scores, key=lambda nom: scores[nom]["F1 classe 2"]["moyenne"], reverse=True)
    lignes = []
    for nom in noms:
        mesures = scores[nom]
        f1 = mesures["F1 classe 2"]
        lignes.append(
            "<tr><td>" + echapper(nom) + "</td>"
            + "".join(
                f"<td>{pourcentage(mesures[m]['moyenne'])}</td>"
                for m in ["Accuracy", "Précision classe 2", "Rappel classe 2"]
            )
            + f"<td><b>{pourcentage(f1['moyenne'])}</b><small> ± "
            + f"{100 * f1['ecart_type']:.2f} points</small></td></tr>"
        )
    return (
        "<table><thead><tr><th>Méthode</th><th>Réussite</th>"
        "<th>Précision volcan</th><th>Rappel volcan</th><th>F1</th>"
        "</tr></thead><tbody>" + "".join(lignes) + "</tbody></table>"
    )


def tableau_plis():
    lignes = []
    for pli in DONNEES["plis_svm_regle"]:
        lignes.append(
            f"<tr><td>{int(pli['Pli'])}</td>"
            f"<td>{pourcentage(pli['F1 classe 2'])}</td>"
            f"<td>{echapper(pli['Paramètres'])}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Pli</th><th>F1 externe</th><th>Paramètres choisis sur l’entraînement</th>"
        "</tr></thead><tbody>" + "".join(lignes) + "</tbody></table>"
    )


scores = DONNEES["scores"]
nom = DONNEES["modele"]
meilleur_f1 = scores[nom]["F1 classe 2"]["moyenne"]
effectifs = DONNEES["classes_predites"]
parametres = DONNEES["parametres_finaux"]
texte_parametres = (
    "Le réglage du SVM a été refait sur toutes les données étiquetées. "
    f"Paramètres retenus : {echapper(parametres)}."
    if parametres else
    "Le modèle retenu utilise les paramètres fixes décrits dans les essais."
)
ecart_vote = (
    scores["SVM RBF sans standardisation (réglé)"]["F1 classe 2"]["moyenne"]
    - scores["Vote SVM RBF + forêt + logistique"]["F1 classe 2"]["moyenne"]
)
analyse_ecart = (
    "Le SVM réglé dépasse le vote de "
    + f"{100 * ecart_vote:.2f}".replace(".", ",")
    + " point de F1 en moyenne."
    if ecart_vote >= 0 else
    "Le vote obtient un F1 moyen supérieur à celui du SVM réglé."
)

document = f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<title>Projet Mars - Détection de volcans</title>
<style>
@page {{ size: A4; margin: 13mm 15mm; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; color: #253343; font-family: Arial, sans-serif; font-size: 10.5pt; line-height: 1.42; }}
.page {{ position: relative; min-height: 262mm; break-after: page; padding-bottom: 13mm; }}
.page:last-child {{ break-after: auto; }}
.haut {{ border-bottom: 2px solid #397b83; padding-bottom: 3mm; color: #397b83; font-size: 9pt; letter-spacing: 1px; }}
h1 {{ font-size: 28pt; line-height: 1.12; color: #19364a; margin: 13mm 0 4mm; }}
h2 {{ font-size: 19pt; color: #19364a; margin: 8mm 0 4mm; }}
h3 {{ font-size: 12pt; color: #28626a; margin: 6mm 0 2mm; }}
p {{ margin: 2mm 0 3mm; }}
table {{ width: 100%; border-collapse: collapse; margin: 4mm 0; font-size: 9pt; }}
th {{ background: #24485c; color: white; text-align: left; padding: 2.4mm 2mm; }}
td {{ border-bottom: 1px solid #d7e0e5; padding: 2.2mm 2mm; vertical-align: top; }}
tr:nth-child(even) td {{ background: #f3f6f7; }}
small {{ font-size: 8pt; color: #536573; }}
.encadre {{ background: #edf4f4; border-left: 3px solid #397b83; padding: 3mm 4mm; margin: 4mm 0; }}
.schema {{ display: flex; align-items: center; gap: 2mm; margin: 5mm 0; }}
.etape {{ flex: 1; padding: 3mm 2mm; background: #edf4f4; border: 1px solid #b8cfd1; text-align: center; font-size: 9pt; }}
.fleche {{ color: #397b83; font-weight: bold; }}
.bas {{ position: absolute; bottom: 0; left: 0; right: 0; border-top: 1px solid #cbd8dd; padding-top: 2mm; font-size: 8pt; color: #536573; display: flex; justify-content: space-between; }}
a {{ color: #28626a; overflow-wrap: anywhere; }}
@media screen {{ body {{ background: #e3e8eb; }} .page {{ background: white; width: 180mm; min-height: 270mm; margin: 8mm auto; padding: 5mm 3mm 15mm; }} .bas {{ bottom: 4mm; }} }}
</style></head><body>
<section class="page">
<div class="haut">PROJET MARS · CLASSIFICATION</div>
<h1>Détection de volcans sur Mars</h1>
<p>Classification d’images à partir de descripteurs HOG</p>
<div class="encadre"><b>Objectif.</b> Prédire si une image contient au moins un volcan. La classe 1 indique une absence de volcan et la classe 2 une présence.</div>
<h2>1. Données et préparation</h2>
<p>Le fichier d’apprentissage contient {format(DONNEES['nombre_train'], ',').replace(',', ' ')} images étiquetées et {format(DONNEES['nombre_attributs'], ',').replace(',', ' ')} attributs par image. Les deux classes comptent chacune 840 images. Le fichier d’évaluation contient {DONNEES['nombre_inconnu']} images sans classe connue.</p>
<p>Les CSV sont lus sans en-tête pour conserver la première observation. Les HOG décrivent les orientations des gradients de l’image [1]. Environ {pourcentage(DONNEES['part_zeros'])} des valeurs sont nulles. Ces zéros sont des valeurs valides.</p>
<p>On compte {DONNEES['attributs_constants']} attributs constants sur le jeu étiqueté. Leur suppression et l’imputation des valeurs manquantes sont ajustées sur les données d’entraînement de chaque pli.</p>
<div class="schema"><div class="etape">Descripteurs HOG</div><span class="fleche">→</span><div class="etape">Préparation</div><span class="fleche">→</span><div class="etape">Modèle</div><span class="fleche">→</span><div class="etape">Classe 1 ou 2</div></div>
<p>Les images inconnues restent à part pendant les essais.</p>
<div class="bas"><span>Projet Mars</span><span>1 / 4</span></div>
</section>
<section class="page">
<div class="haut">PROJET MARS · MÉTHODE</div>
<h2>2. Méthodes testées</h2>
<p>Les premiers essais comparent notamment Bayes naïf, les voisins proches, la régression logistique, les arbres, les SVM et les méthodes d’ensemble du cours. Le SVM utilise une frontière de décision entre les classes [2].</p>
<p>Les essais suivants comparent des combinaisons de SVM, de forêt aléatoire et de régression logistique. Le vote souple combine leurs probabilités. L’empilement apprend une régression logistique sur les prédictions hors pli des modèles de base.</p>
<p>Le vote testé utilise un SVM RBF avec C = 1 et gamma = scale, une forêt de 150 arbres et une régression logistique. Le bagging utilise huit SVM linéaires. PCA 200 + SVM RBF est aussi comparé.</p>
<h3>Préparation des attributs</h3>
<p>Les premiers modèles utilisent une standardisation. Une autre piste retire cette étape et teste une PCA de 50, 100 ou 200 composantes, ainsi qu’un SVM sans PCA. Le choix est évalué sur les données disponibles.</p>
<h3>Validation</h3>
<p>Les cinq plis stratifiés utilisent la graine 2026. Chaque image est évaluée une fois hors de son ensemble d’entraînement. La classe positive est « avec volcan ».</p>
<p>Le taux de réussite mesure la part de toutes les bonnes réponses. La précision volcan mesure la part des prédictions « avec volcan » qui sont correctes. Le rappel volcan mesure la part des images avec volcan retrouvées. Le score F1 combine précision et rappel.</p>
<p>Pour le SVM réglé, une recherche sur trois plis internes choisit PCA, C et gamma selon le F1. Le pli externe reste réservé à l’évaluation [3].</p>
<div class="bas"><span>Projet Mars</span><span>2 / 4</span></div>
</section>
<section class="page">
<div class="haut">PROJET MARS · RÉSULTATS</div>
<h2>3. Comparaison sur cinq plis</h2>
<p>Les scores sont des moyennes des cinq plis. L’écart-type du F1 décrit leur variation.</p>
{tableau_resultats()}
<div class="encadre"><b>Modèle retenu.</b> {echapper(nom)} obtient un F1 moyen de {pourcentage(meilleur_f1)}. Les écarts entre les premiers modèles sont à lire avec prudence.</div>
<p>{analyse_ecart} Cet écart est faible au regard de la variation entre les plis.</p>
<h3>Recherche imbriquée du SVM</h3>
<p>La grille teste C = 1, 3, 10 et gamma = scale ou auto, avec ou sans PCA. Les paramètres sont choisis séparément dans chaque pli externe.</p>
{tableau_plis()}
<div class="bas"><span>Projet Mars</span><span>3 / 4</span></div>
</section>
<section class="page">
<div class="haut">PROJET MARS · CONCLUSION</div>
<h2>4. Prédiction et limites</h2>
<p>Après la comparaison, le modèle retenu est réentraîné sur les {DONNEES['nombre_train']} images étiquetées. {texte_parametres}</p>
<p>Le fichier <b>prediction.csv</b> contient {DONNEES['nombre_inconnu']} lignes dans l’ordre des images inconnues. Il prévoit {effectifs.get('1', 0)} images sans volcan et {effectifs.get('2', 0)} avec volcan.</p>
<h3>Limites et perspectives</h3>
<p>Les mêmes données ont servi aux premiers essais et au choix des candidats. Même avec une recherche imbriquée pour le SVM, la comparaison finale peut rester optimiste. Une nouvelle base indépendante permettrait de vérifier le résultat.</p>
<p>Les classes des images inconnues ne sont pas disponibles. Leur taux de réussite réel ne peut donc pas être calculé ici. Aucun retour du professeur sur une prédiction intermédiaire n’a été fourni au moment de ce rapport.</p>
<h3>Bibliographie</h3>
<p>[1] N. Dalal et B. Triggs, « Histograms of Oriented Gradients for Human Detection », CVPR, 2005. <a href="https://doi.org/10.1109/CVPR.2005.177">doi:10.1109/CVPR.2005.177</a></p>
<p>[2] C. Cortes et V. Vapnik, « Support-Vector Networks », Machine Learning, 20, 273-297, 1995. <a href="https://doi.org/10.1007/BF00994018">doi:10.1007/BF00994018</a></p>
<p>[3] Scikit-learn, « Nested versus non-nested cross-validation ». <a href="https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html">Documentation</a>. Version utilisée : {echapper(DONNEES['version_sklearn'])}.</p>
<p>Supports du cours de machine learning, chapitres sur les SVM, les méthodes d’ensemble et la réduction de dimension.</p>
<div class="bas"><span>Projet Mars</span><span>4 / 4</span></div>
</section>
</body></html>"""

SORTIE.mkdir(exist_ok=True)
source = SORTIE / "rapport.html"
source.write_text(document, encoding="utf-8")
pdf = SORTIE / "pdf" / "rapport.pdf"
pdf.parent.mkdir(exist_ok=True)
chemins = [
    os.environ.get("CHROME_PATH"),
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    shutil.which("chrome"),
]
navigateur = next((p for p in chemins if p and Path(p).is_file()), None)
if navigateur:
    with TemporaryDirectory(prefix="mars_rapport_") as profil:
        fichier_temporaire = Path(profil) / "rapport.pdf"
        commande = [
            navigateur, "--headless", "--disable-gpu", "--disable-breakpad",
            "--disable-crash-reporter", "--disable-background-networking",
            "--no-pdf-header-footer", f"--user-data-dir={profil}/profil",
            f"--print-to-pdf={fichier_temporaire}", source.as_uri(),
        ]
        resultat = subprocess.run(commande, capture_output=True, timeout=120)
        if resultat.returncode and os.name == "nt":
            # Certains environnements Windows isolés bloquent le rendu en arrière-plan.
            resultat = subprocess.run(
                [commande[0], "--no-sandbox", *commande[1:]],
                capture_output=True, timeout=120,
            )
        if resultat.returncode or not fichier_temporaire.is_file():
            raise RuntimeError("Le navigateur n’a pas créé le PDF.")
        shutil.copyfile(fichier_temporaire, pdf)
    print("Rapport créé :", pdf)
else:
    print("HTML créé :", source, "- ouvrir dans un navigateur pour imprimer en PDF.")
