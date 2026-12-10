# VisualSearch — Intelligent Image Search by Visual Similarity (CBIR)


## 1. Contexte et objectif

VisualSearch retrouve les K images les plus proches d'une image importée, sans utiliser son nom. Le système compare la couleur (HSV), la texture (LBP) et les contours (HOG). Exemple : importer une moto et retrouver les motos visuellement proches dans la galerie.

Le projet couvre les quatre étapes exigées : prétraitement, extraction, apprentissage et reconnaissance. PCA et optimisation des poids constituent la partie apprentissage ; l'indexation seule ne suffit pas.

## 2. Équipe et responsabilités

| Lot | Responsable | Mission | Branche |
|---|---|---|---|
| 1 | Maryem Mafrouz | Dataset, prétraitement, HSV/LBP/HOG, export et tests | `lot1-features` |
| 2 | Yassine Zairi | PCA, optimisation des poids, évaluation | `lot2-training` |
| 3 | Saad Abouelfath | Index, distances, Top-K, Streamlit et intégration | `lot3-search` |

## 3. Architecture

### Offline : préparation avant utilisation

```mermaid
flowchart TD
 A[Caltech 101] --> B[Lot 1 : préparation et extraction HSV LBP HOG]
 B --> C[features.npz et manifest.csv]
 C --> D[Lot 2 : PCA sur train et poids sur validation]
 D --> E[model.joblib et config.json]
 C --> F[Lot 3 : construction de la galerie train]
 E --> F
 F --> G[index.npz]
```

### Online : recherche d'une nouvelle image

```mermaid
flowchart TD
 U[Utilisateur : image JPG ou PNG] --> S[Streamlit]
 S --> X[Lot 1 : extract_features]
 X --> T[Lot 2 : transform_features]
 M[Modèle figé] --> T
 T --> R[Lot 3 : distances et tri]
 I[Index galerie train] --> R
 R --> K[Top-K images similaires]
 K --> S
```

La phase online ne réentraîne jamais le modèle. Streamlit appelle directement les fonctions Python ; aucune API REST ni base SQL n'est nécessaire pour le MVP.

## 4. Technologies

| Outil | Rôle |
|---|---|
| Python 3.11 ou 3.12 | Langage recommandé |
| Pillow, OpenCV | Lecture RGB, resize, HSV, niveaux de gris |
| Scikit-image | LBP, HOG |
| NumPy, Pandas | Vecteurs, NPZ et CSV |
| Scikit-learn, Joblib | PCA et sauvegarde du modèle |
| SciPy | Distances |
| Streamlit, Matplotlib | Interface et graphiques |
| pytest | Tests |
| GitHub, GitHub Projects | Collaboration et Kanban |

## 5. Dataset et protocole

Source : [Caltech 101](https://www.kaggle.com/datasets/mariscol/caltech101). Vérifier les conditions de licence avant redistribution. Sélection proposée : 25 catégories, maximum 40 images par catégorie, jusqu'à 1 000 images. Supprimer les doublons avant séparation stratifiée, graine 42. Train 70 %, validation 15 %, test 15 %. La galerie contient uniquement train ; validation sert à choisir les paramètres et test à l'évaluation finale. Commencer par cinq images pour vérifier les descripteurs, puis étendre.

## 6. Structure cible du dépôt

```text
VisualSearch/
├── README.md                    # Documentation commune
├── requirements.txt             # Dépendances Python
├── .gitignore                   # Exclusions Git
├── app.py                       # Interface Streamlit (L3)
├── configs/
│   └── feature_config.json      # Paramètres versionnés (L1)
├── data/
│   ├── raw/                     # Images téléchargées (local)
│   ├── dataset/                 # Images sélectionnées (local)
│   └── manifest.csv             # IDs, chemins, labels, splits (L1)
├── src/
│   ├── __init__.py
│   ├── features/                # LOT 1 — Maryem
│   │   ├── __init__.py
│   │   ├── prepare_dataset.py   # Sélection, doublons, partitions
│   │   ├── preprocess.py        # RGB, resize, HSV, gris
│   │   ├── hsv.py               # Histogramme couleur
│   │   ├── lbp.py               # Histogramme texture
│   │   ├── hog.py               # Contours
│   │   ├── extract.py           # Fonction extract_features
│   │   └── export_features.py   # Export NPZ et vérification
│   ├── training/                # LOT 2 — Yassine
│   │   ├── __init__.py
│   │   ├── train.py             # Fit PCA sur train
│   │   ├── optimize_weights.py  # Sélection sur validation
│   │   ├── transform.py         # Transformation réutilisable
│   │   └── evaluate.py          # P@K, Recall@K, mAP
│   └── search/                  # LOT 3 — Saad
│       ├── __init__.py
│       ├── build_index.py       # Galerie train transformée
│       ├── similarity.py        # Distances pondérées
│       └── search.py            # Recherche Top-K
├── artifacts/                   # Fichiers générés localement
│   ├── features.npz
│   ├── model.joblib
│   ├── config.json
│   └── index.npz
├── reports/
│   └── metrics.csv              # Résultats expérimentaux
├── docs/
│   └── contracts.md             # Contrats versionnés
└── tests/
    ├── test_features.py
    ├── test_training.py
    ├── test_search.py
    └── test_integration.py
```

Les fichiers ci-dessus sont des livrables prévus, pas des modules déjà implémentés. Les chemins du manifeste sont relatifs à `data/dataset/`.

## 7. Lot 1 — Extraction visuelle

Entrée : image RGB uint8 H×W×3. Redimensionner à 128×128. HSV : histogramme conjoint 8×4×4, normalisé L1 (128 valeurs). LBP : gris uint8, P=8, R=1, uniform, histogramme L1 (10 valeurs). HOG : gris, 9 orientations, cellules 8×8, blocs 2×2, L2-Hys (8100 valeurs). Sorties float32 finies. Tester images gris/RGBA après conversion RGB et rejeter les images invalides. Exporter les trois blocs séparément, sans PCA.

## 8. Lot 2 — Apprentissage

Ajuster la PCA sur HOG train uniquement (64 composantes si possible), puis normaliser L2. Conserver HSV/LBP en histogrammes L1. Tester les poids non négatifs de somme 1 sur validation (grille de pas 0,1). Choisir selon mAP, figer puis tester. Sauvegarder les transformations et les paramètres. Comparer HSV seul, HSV+LBP, fusion complète, fusion+PCA, fusion+PCA+poids optimisés.

## 9. Lot 3 — Recherche

Construire l'index avec les images train et le modèle figé. Calculer D = wHSV*dHSV + wLBP*dLBP + wHOG*dHOG. Utiliser Hellinger pour HSV/LBP et euclidienne divisée par 2 pour HOG normalisé L2 ; traiter les vecteurs nuls explicitement. Trier par distance croissante, afficher Top 3/5/10. Une distance n'est pas une probabilité. Reconstruire l'index si le modèle change.

## 10. Contrats de données v1

### C1 — Lot 1 → Lot 2 : données d'entraînement

`data/manifest.csv` : `image_id,relative_path,label,split` ; IDs uniques, split train/val/test.

```csv
image_id,relative_path,label,split
M001,motorbikes/image_0001.jpg,motorbikes,train
M002,motorbikes/image_0002.jpg,motorbikes,val
```

| Clé de artifacts/features.npz | Type | Dimensions |
|---|---|---|
| image_ids | Unicode | (N,) |
| hsv | float32 | (N,128) |
| lbp | float32 | (N,10) |
| hog | float32 | (N,8100) |

Ordre identique au manifeste, aucune valeur NaN/Inf. Fournir `configs/feature_config.json` avec version, paramètres et versions des bibliothèques. Charger NPZ avec `allow_pickle=False`.

### C2 — Lot 1 → Lot 3 : extraction en ligne

```python
extract_features(image_rgb) -> dict
```

Entrée RGB uint8 H×W×3 ; sortie `hsv`, `lbp`, `hog` float32 de formes (128,), (10,), (8100,). Prétraitement inclus ; ValueError si entrée invalide.

### C3 — Lot 2 → Lot 3 : modèle

`artifacts/model.joblib`, `artifacts/config.json` et `reports/metrics.csv`. Config : feature_version, model_version, poids, dimensions et métrique. `transform_features(features, model)` retourne trois blocs transformés identiques pour galerie et requête. Charger uniquement un modèle de confiance.

### C4 — Moteur → Interface

```python
search(image_rgb, k) -> list[dict]
```

Exemple fictif :
```json
[{"image_id":"M001","relative_path":"motorbikes/image_0001.jpg","label":"motorbikes","distance":0.08,"rank":1}]
```

K entier positif inférieur ou égal à la taille de galerie. Résultats triés, rang à partir de 1. Toute modification de contrat exige accord des trois membres et nouvelle version.

## 11. Installation (Windows PowerShell)

```powershell
git clone https://github.com/Maryem-M-c/VisualSearch.git
cd VisualSearch
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Python 3.12 doit être installé pour cette commande ; Python 3.11 est une alternative. Les commandes suivantes seront utilisables après implémentation des modules et de leurs CLI :

```powershell
python -m src.features.prepare_dataset
python -m src.features.export_features
python -m src.training.train
python -m src.training.evaluate
python -m src.search.build_index
python -m pytest
python -m streamlit run app.py
```

## 12. Évaluation

Pertinence = même catégorie que la requête. Precision@5 = pertinents parmi les 5 premiers / 5. Recall@5 = pertinents retrouvés / pertinents de la galerie. mAP = moyenne des AP sur classement complet. Mesurer aussi latence et taille d'index. Même galerie et mêmes requêtes pour toutes les versions ; aucun réglage sur test.

| Version | P@5 | mAP | Latence |
|---|---|---|---|
| HSV seul | À mesurer | À mesurer | À mesurer |
| Fusion complète | À mesurer | À mesurer | À mesurer |
| Modèle optimisé | À mesurer | À mesurer | À mesurer |

## 13. Organisation GitHub

Branches : main (stable), lot1-features, lot2-training, lot3-search. Issues assignées par lot. Kanban : Backlog → To do → In progress → Review → Done. Pull requests vers main après revue et tests. Ne pas pousser dataset, environnement virtuel ni artefacts lourds. Documenter les sources et licences du code réutilisé et les améliorations.

| Sprint | Lot 1 | Lot 2 | Lot 3 |
|---|---|---|---|
| S0 | Dataset, contrats | Protocole ML | Dépôt, maquette |
| S1 | Extraction, tests | Baseline | Recherche fictive |
| S2 | Export complet | PCA, poids | Index, interface |
| S3 | Corrections | Évaluation finale | Intégration, démo |

## 14. Critères de livraison

- L1 : manifeste et NPZ alignés, dimensions conformes, extraction reproductible.
- L2 : fit train seulement, poids valides, modèle sauvegardé, métriques réelles.
- L3 : Top-K trié, chemins valides, erreurs explicites, interface fonctionnelle.
- Intégration : une requête traverse les trois lots ; documentation et tests reproductibles.

## 15. Références

- [Caltech 101](https://www.kaggle.com/datasets/mariscol/caltech101)
- [Scikit-image — Feature extraction](https://scikit-image.org/docs/stable/api/skimage.feature.html)
- [Scikit-learn — PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
