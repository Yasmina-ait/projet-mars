"""Génère le compte rendu HTML et PDF à partir des résultats du notebook."""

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
COMPLEMENTS = json.loads((SORTIE / "analyses_complementaires.json").read_text(encoding="utf-8"))


def echapper(valeur):
    return html.escape(str(valeur))


def pct(valeur):
    return f"{100 * valeur:.2f} %".replace(".", ",")


def lignes_scores():
    lignes = []
    scores = DONNEES["scores"]
    for nom in sorted(scores, key=lambda n: scores[n]["F1 classe 2"]["moyenne"], reverse=True):
        s = scores[nom]
        lignes.append(
            f"<tr><td>{echapper(nom)}</td><td>{pct(s['Accuracy']['moyenne'])}</td>"
            f"<td>{pct(s['Précision classe 2']['moyenne'])}</td>"
            f"<td>{pct(s['Rappel classe 2']['moyenne'])}</td>"
            f"<td><b>{pct(s['F1 classe 2']['moyenne'])}</b>"
            f"<small> ± {100*s['F1 classe 2']['ecart_type']:.2f} pts</small></td></tr>"
        )
    return "".join(lignes)


def lignes_comparaison():
    noms = {"RBF final, PCA 200": "RBF PCA 200, paramètres fixes"}
    return "".join(
        f"<tr><td>{echapper(noms.get(r['Méthode'], r['Méthode']))}</td><td>{pct(r['Accuracy'])}</td>"
        f"<td>{pct(r['Précision classe 2'])}</td><td>{pct(r['Rappel classe 2'])}</td>"
        f"<td><b>{pct(r['F1 classe 2'])}</b></td></tr>"
        for r in COMPLEMENTS["moyennes"]
    )


def lignes_annexe(cle="essais_initiaux"):
    return "".join(
        f"<tr><td>{echapper(r['Méthode'])}</td><td>{pct(r['Accuracy'])}</td>"
        f"<td>{pct(r['Précision classe 2'])}</td><td>{pct(r['Rappel classe 2'])}</td>"
        f"<td>{pct(r['F1 classe 2'])}</td><td>{r['Secondes']:.1f}</td></tr>"
        for r in COMPLEMENTS[cle]
    )


def tableau(entetes, lignes):
    return ("<table><thead><tr>" + "".join(f"<th>{e}</th>" for e in entetes)
            + "</tr></thead><tbody>" + lignes + "</tbody></table>")


def bas(numero):
    return f'<div class="bas"><span>Projet Mars</span><span>{numero} / 6</span></div>'


comparaison = {r["Méthode"]: r for r in COMPLEMENTS["moyennes"]}
standard = comparaison["RBF standardisé, C=1"]["F1 classe 2"]
sans_standard = comparaison["RBF sans standardisation, C=1"]["F1 classe 2"]
lineaire = comparaison["Linéaire, PCA 200"]["F1 classe 2"]
rbf = comparaison["RBF final, PCA 200"]["F1 classe 2"]
m = COMPLEMENTS["matrice_finale"]
effectifs = DONNEES["classes_predites"]
nom = DONNEES["modele"]

document = f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<title>Projet Mars - Détection de volcans</title>
<style>
@page {{ size: A4; margin: 13mm 15mm; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; color: #253343; font: 10.5pt/1.42 Arial, sans-serif; }}
.page {{ position: relative; min-height: 262mm; break-after: page; padding-bottom: 13mm; }}
.page:last-child {{ break-after: auto; }}
.haut {{ border-bottom: 2px solid #397b83; padding-bottom: 3mm; color: #397b83; font-size: 9pt; letter-spacing: 1px; }}
h1 {{ font-size: 26pt; line-height: 1.12; color: #19364a; margin: 8mm 0 3mm; }}
h2 {{ font-size: 18pt; color: #19364a; margin: 6mm 0 3mm; }}
h3 {{ font-size: 12pt; color: #28626a; margin: 4mm 0 2mm; }}
p {{ margin: 2mm 0 3mm; }}
table {{ width: 100%; border-collapse: collapse; margin: 3mm 0; font-size: 8.5pt; }}
th {{ background: #24485c; color: white; text-align: left; padding: 2mm 1.5mm; }}
td {{ border-bottom: 1px solid #d7e0e5; padding: 1.8mm 1.5mm; vertical-align: top; }}
tr:nth-child(even) td {{ background: #f3f6f7; }}
small, figcaption {{ font-size: 8pt; color: #536573; }}
.encadre {{ background: #edf4f4; border-left: 3px solid #397b83; padding: 3mm 4mm; margin: 3mm 0; }}
.schema {{ display: flex; align-items: center; gap: 1mm; margin: 3mm 0; }}
.etape {{ flex: 1; padding: 2.5mm 1mm; background: #edf4f4; border: 1px solid #b8cfd1; text-align: center; font-size: 8.5pt; }}
.fleche {{ color: #397b83; font-weight: bold; }}
.figures {{ display: flex; align-items: flex-start; justify-content: space-between; gap: 3mm; margin-top: 4mm; }}
figure {{ margin: 0; }}
.photos {{ display: flex; gap: 2mm; }}
.photos img {{ width: 33mm; height: 33mm; object-fit: contain; }}
.graphique img {{ width: 102mm; }}
.bas {{ position: absolute; bottom: 0; left: 0; right: 0; border-top: 1px solid #cbd8dd; padding-top: 2mm; font-size: 8pt; color: #536573; display: flex; justify-content: space-between; }}
a {{ color: #28626a; overflow-wrap: anywhere; }}
.compact td, .compact th {{ padding: 1.4mm 1.5mm; }}
@media screen {{ body {{ background: #e3e8eb; }} .page {{ background: white; width: 180mm; min-height: 270mm; margin: 8mm auto; padding: 5mm 3mm 15mm; }} .bas {{ bottom: 4mm; }} }}
</style></head><body>
<section class="page">
<div class="haut">PROJET MARS · CLASSIFICATION</div>
<h1>Détection de volcans sur Mars</h1>
<p>Classification d’images à partir de descripteurs HOG</p>
<div class="encadre"><b>Objectif.</b> Prédire la présence d’au moins un volcan. La classe 1 signifie « sans volcan » et la classe 2 « avec volcan ».</div>
<h2>1. Données et pipeline final</h2>
<p>Le fichier d’apprentissage contient 1 680 images étiquetées et 3 600 attributs par image. Chaque classe contient 840 images. Les 420 images inconnues restent à part.</p>
<p>Les CSV sont lus sans en-tête. Les HOG décrivent les orientations des gradients [1]. Environ {pct(DONNEES['part_zeros'])} des valeurs sont nulles. Les zéros sont valides.</p>
<div class="schema">
<div class="etape">Imputation<br>médiane</div><span class="fleche">→</span>
<div class="etape">Suppression des<br>constantes</div><span class="fleche">→</span>
<div class="etape">PCA<br>200 composantes</div><span class="fleche">→</span>
<div class="etape">SVM RBF<br>C = 3, gamma = scale</div>
</div>
<p>Le pipeline final ne standardise pas les attributs. Les transformations sont ajustées sur l’entraînement de chaque pli.</p>
<div class="figures">
<figure><div class="photos">
<img src="../rapport/figures/sans_volcan_sujet.png" alt="Exemple sans volcan">
<img src="../rapport/figures/avec_volcan_sujet.png" alt="Exemple avec volcan">
</div><figcaption>Figure 1. Sans volcan / avec volcan. Extraits des figures 1 et 2 du sujet de projet, p. 1.</figcaption></figure>
<figure class="graphique"><img src="../rapport/figures/zeros.png" alt="Histogramme de la part de zéros par attribut">
<figcaption>Figure 2. Part de zéros par attribut sur le jeu étiqueté.</figcaption></figure>
</div>
{bas(1)}
</section>
<section class="page">
<div class="haut">PROJET MARS · MÉTHODE</div>
<h2>2. Protocole</h2>
<p>Les premiers essais comparent des méthodes du cours, puis des combinaisons de SVM, de forêt et de régression logistique. Les résultats initiaux figurent en annexe.</p>
<h3>Comparaison des préparations</h3>
<p>Les premiers modèles étaient standardisés. Une standardisation donne davantage de poids aux variations des attributs rares. Sur des HOG riches en zéros, cela peut modifier les distances utiles au noyau RBF. Le test de la page 3 vérifie l’effet sur ces données.</p>
<p>Pour isoler cette étape, les deux SVM RBF utilisent C = 1 et gamma = scale, sans PCA. La seule différence de préparation est la standardisation. Gamma est calculé par le SVM sur les données transformées.</p>
<h3>Recherche imbriquée</h3>
<p>Cinq plis stratifiés, graine 2026, servent à l’évaluation. Pour le SVM réglé, trois plis internes choisissent C parmi 1, 3 et 10, gamma parmi scale et auto, et la PCA parmi aucune, 50, 100 ou 200 composantes. Le choix maximise le F1 de la classe 2 [3].</p>
<p>Les méthodes fixes sont évaluées sur les mêmes cinq plis externes. Le SVM réglé est réentraîné sur tout le jeu étiqueté après le choix du modèle.</p>
<h3>Mesures</h3>
<p>Le taux de réussite est la part de bonnes réponses. La précision volcan est la part des prédictions « avec volcan » qui sont correctes. Le rappel volcan est la part des images avec volcan retrouvées. Le F1 combine précision et rappel.</p>
<p>Le SVM RBF permet une frontière non linéaire [2]. Le test du noyau linéaire avec la même PCA et le même C aide à comparer les deux formes de frontière.</p>
{bas(2)}
</section>
<section class="page">
<div class="haut">PROJET MARS · RÉSULTATS</div>
<h2>3. Résultats sur cinq plis</h2>
<p>Les scores sont des moyennes des plis. Pour le SVM réglé, les paramètres sont choisis dans les plis internes. Les autres modèles gardent leurs paramètres fixes.</p>
{tableau(["Méthode", "Réussite", "Précision", "Rappel", "F1 ± écart-type"], lignes_scores())}
<div class="encadre"><b>Modèle retenu.</b> SVM RBF sans standardisation, avec PCA 200, C = 3, gamma = scale.</div>
<h3>Comparaisons à paramètres fixés</h3>
{tableau(["Méthode", "Réussite", "Précision", "Rappel", "F1"], lignes_comparaison())}
<p>Sans standardisation, le F1 passe de {pct(standard)} à {pct(sans_standard)} pour C = 1. Avec PCA 200 et C = 3, le RBF obtient {pct(rbf)} contre {pct(lineaire)} pour le linéaire.</p>
<p><b>Estimation à retenir : 86,96 % de F1.</b> Elle provient de la validation imbriquée. Le score de 87,83 % du RBF à paramètres fixes est optimiste, car ces paramètres ont été choisis à partir de l’ensemble des données.</p>
<h3>Matrice de validation imbriquée</h3>
<p>Chaque prédiction provient du pli externe, après choix des paramètres sur les seuls plis internes.</p>
{tableau(["Classe réelle", "Prévu sans volcan", "Prévu avec volcan"], f"<tr><td>Sans volcan</td><td>{m[0][0]}</td><td>{m[0][1]}</td></tr><tr><td>Avec volcan</td><td>{m[1][0]}</td><td>{m[1][1]}</td></tr>")}
{bas(3)}
</section>
<section class="page">
<div class="haut">PROJET MARS · INTERPRÉTATION</div>
<h2>4. Interprétation et perspectives</h2>
<p>Le RBF dépasse le noyau linéaire dans la comparaison à PCA 200 et C = 3. Une explication possible est que certaines combinaisons de gradients séparent les classes avec une frontière courbe. Le score seul ne démontre pas cette cause.</p>
<p>Ici, la précision dépasse le rappel. Les prédictions positives sont relativement fiables, mais des images avec volcan restent classées sans volcan. Dans la matrice, {m[1][0]} images avec volcan sont manquées et {m[0][1]} images sans volcan sont classées avec volcan.</p>
<h3>Travail propre au projet</h3>
<p>Les essais incluent des adaptations pédagogiques de Wagging, LogitBoost et EmphasisBoost. Wagging pondère les exemples aléatoirement. LogitBoost utilise 50 arbres de profondeur 1 et un taux de 0,1. EmphasisBoost utilise 50 arbres de profondeur 1 et lambda = 0,5. Ces variantes sont des méthodes connues adaptées au notebook.</p>
<p>La comparaison sans standardisation, puis la recherche de PCA et de paramètres, constituent une piste adaptée aux HOG de ce projet. Le gain sur le vote reste faible et les données ont servi aux choix précédents.</p>
<h3>Suites possibles</h3>
<p>Vérifier l’ordre spatial des HOG avant de comparer des regroupements par zone de l’image. Ajuster le seuil de décision sur des plis internes si l’on souhaite retrouver plus de volcans, puis mesurer le coût en fausses alertes.</p>
<p>Le CSV final contient {effectifs.get('1', 0)} classes 1 et {effectifs.get('2', 0)} classes 2. Les classes réelles des images inconnues ne sont pas disponibles pour mesurer le score final.</p>
<h3>Bibliographie</h3>
<p>[1] N. Dalal et B. Triggs, « Histograms of Oriented Gradients for Human Detection », CVPR, 2005. <a href="https://doi.org/10.1109/CVPR.2005.177">doi:10.1109/CVPR.2005.177</a></p>
<p>[2] C. Cortes et V. Vapnik, « Support-Vector Networks », Machine Learning, 20, 273-297, 1995. <a href="https://doi.org/10.1007/BF00994018">doi:10.1007/BF00994018</a></p>
<p>[3] Scikit-learn, <a href="https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html">Nested versus non-nested cross-validation</a>. Version utilisée : {echapper(DONNEES['version_sklearn'])}.</p>
{bas(4)}
</section>
<section class="page">
<div class="haut">PROJET MARS · ANNEXE</div>
<h2>Annexe. Premiers essais</h2>
<p>Découpage stratifié 80 % entraînement et 20 % validation, graine 42. Imputation médiane, suppression des constantes et standardisation apprises sur l’entraînement. La classe positive est « avec volcan ». Les temps sont en secondes.</p>
{tableau(["Méthode", "Réussite", "Précision", "Rappel", "F1", "Temps"], lignes_annexe())}
<h3>Paramètres principaux</h3>
<p>Les SVM initiaux utilisent C = 1 et gamma = scale. Les voisins sont testés avec k = 3, 5 et 11. La forêt utilise 150 arbres, le bagging 30 arbres et Wagging 30 arbres pondérés. Les méthodes de boosting utilisent 50 étapes au maximum.</p>
<p>Ces scores proviennent d’un seul découpage. Ils servent à explorer les méthodes. Les résultats sur cinq plis sont présentés en page 3.</p>
{bas(5)}
</section>
<section class="page">
<div class="haut">PROJET MARS · ANNEXE</div>
<h2>Annexe. Combinaisons testées</h2>
<p>Même découpage 80 % / 20 %, graine 42. Les essais utilisent la préparation standardisée du premier protocole. Les références et les combinaisons sont évaluées sur les mêmes images de validation.</p>
<div class="compact">{tableau(["Méthode", "Réussite", "Précision", "Rappel", "F1", "Temps (s)"], lignes_annexe("essais_combinaisons"))}</div>
<h3>Lecture</h3>
<p>PCA réduit le nombre d’attributs. Le vote combine les probabilités. Le bagging entraîne plusieurs SVM sur des échantillons différents. L’empilement utilise trois plis internes.</p>
<p>La comparaison sur cinq plis et la recherche imbriquée sont présentées en page 3. Les résultats de cette annexe proviennent d’un seul découpage.</p>
{bas(6)}
</section>
</body></html>"""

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
        temporaire = Path(profil) / "rapport.pdf"
        commande = [
            navigateur, "--headless", "--disable-gpu", "--disable-breakpad",
            "--disable-crash-reporter", "--disable-background-networking",
            "--no-pdf-header-footer", f"--user-data-dir={profil}/profil",
            f"--print-to-pdf={temporaire}", source.as_uri(),
        ]
        resultat = subprocess.run(commande, capture_output=True, timeout=120)
        if resultat.returncode and os.name == "nt":
            resultat = subprocess.run([commande[0], "--no-sandbox", *commande[1:]],
                                       capture_output=True, timeout=120)
        if resultat.returncode or not temporaire.is_file():
            raise RuntimeError("Le navigateur n’a pas créé le PDF.")
        shutil.copyfile(temporaire, pdf)
    print("Rapport créé :", pdf)
else:
    print("HTML créé :", source, "- ouvrir dans un navigateur pour imprimer en PDF.")
