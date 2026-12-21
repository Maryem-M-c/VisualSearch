# VisualSearch — Recherche d'images par similarité visuelle



VisualSearch est une application de recherche d'images par contenu (CBIR, *Content-Based Image Retrieval*). Elle retrouve les images les plus proches d'une image requête en analysant leurs couleurs, leurs textures et leurs formes, sans rechercher par nom de fichier ni par texte.

**État du projet au 19 décembre 2026 :** version intégrée sur la branche `main` (commit fonctionnel `7aac446`), 44 tests réussis et quatre interfaces Streamlit vérifiées manuellement.

## Sommaire

- [Objectifs et fonctionnalités](#1-objectifs-et-fonctionnalités)
- [Architecture](#2-architecture)
- [Dataset](#3-dataset)
- [Extraction des caractéristiques](#4-lot-1--extraction-des-caractéristiques)
- [Apprentissage et optimisation](#5-lot-2--apprentissage-et-optimisation)
- [Moteur de recherche](#6-lot-3--moteur-de-recherche)
- [Interfaces](#7-interface-streamlit)
- [Résultats](#8-résultats-expérimentaux)
- [Structure et contrats](#9-structure-du-projet)
- [Installation et exécution](#11-installation-et-exécution)
- [Tests, limites et organisation](#12-tests-et-validation)

## 1. Objectifs et fonctionnalités

- Préparer une base publique de taille modeste, Caltech-101, utilisable sur CPU.
- Extraire des signatures visuelles numériques par HSV, LBP et HOG.
- Apprendre une représentation plus compacte grâce à PCA et optimiser les poids de fusion.
- Comparer une image requête aux images d'une galerie et retourner les Top-K résultats.
- Évaluer les performances sur des données de test indépendantes.
- Visualiser les traitements et les métriques dans une application Streamlit.

Le projet couvre donc le cycle complet : **prétraitement → feature extraction → training → recognition**.

## 2. Architecture

### Phase offline — Préparation et apprentissage

Cette phase est effectuée avant la recherche interactive. Les transformations apprises sont conservées dans un modèle réutilisable.

```mermaid
flowchart TD
    A["Caltech-101 : 1 000 images"] --> B["Lot 1 : préparation et prétraitement"]
    B --> C["HSV 128 + LBP 10 + HOG 8 100"]
    C --> D["features.npz + manifest.csv"]
    D --> E["Lot 2 : StandardScaler + PCA sur Train"]
    E --> F["Optimisation des poids sur Validation"]
    F --> G["model.joblib"]
    F --> H["Évaluation Test contre Train"]
    H --> J["reports/metrics.csv"]
    D --> I["Lot 3 : indexation des 1 000 images"]
    G --> I
    I --> K["index.npz : 1 000 × 266"]
```

### Phase online — Recherche d'une image

```mermaid
flowchart TD
    A["Image importée dans Streamlit"] --> B["Prétraitement RGB / HSV / GRAY"]
    B --> C["Extraction : 8 238 caractéristiques"]
    C --> D["Transformation avec le modèle appris : 266 dimensions"]
    M["model.joblib"] --> D
    D --> F["Exclusion des fichiers identiques par SHA-256"]
    I["index.npz"] --> F
    F --> E["Comparaison cosinus ou euclidienne"]
    E --> G["Classement Top-K"]
    G --> H["Affichage des images, scores et temps"]
    A --> V["Analyse visuelle de la même image"]
```

Aucune API REST, base SQL ou réentraînement lors d'une requête n'est nécessaire : Streamlit appelle les fonctions Python directement.

## 3. Dataset

**Source :** Caltech-101, archive téléchargée depuis Kaggle (version identifiée lors de la préparation : Bikram Saha, « Caltech-101 Dataset »). Le dossier source attendu est `data/raw/caltech-101/`. Le dossier de fond `BACKGROUND_Google` est exclu.

| Indicateur | Valeur |
|---|---:|
| Catégories retenues | 25 |
| Images par catégorie | 40 |
| Images sélectionnées | 1 000 |
| Taille de prétraitement | 128 × 128 pixels |
| Graine de sélection | 42 |
| Train | 700 (70 % ; 28 par classe) |
| Validation | 150 (15 % ; 6 par classe) |
| Test | 150 (15 % ; 6 par classe) |

La sélection est équilibrée, les fichiers illisibles sont écartés et les doublons binaires détectés par SHA-256 sont exclus pendant la préparation. Les images proches mais non identiques ne sont pas nécessairement détectées comme doublons.

Catégories retenues dans l'exécution documentée : airplanes, bonsai, brain, brontosaurus, car_side, cougar_face, cup, dragonfly, elephant, emu, grand_piano, helicopter, ibis, kangaroo, laptop, Leopards, lobster, Motorbikes, nautilus, pyramid, saxophone, schooner, soccer_ball, umbrella, yin_yang.

**Deux usages distincts de la galerie :**
- Évaluation scientifique : 150 requêtes Test, comparées aux 700 images Train.
- Recherche dans l'application : les 1 000 images indexées, avec exclusion de l'image strictement identique à la requête.

Les images sont conservées localement et exclues de Git. Respecter les conditions de licence du dataset avant toute redistribution.

## 4. Lot 1 — Extraction des caractéristiques

Les images sont chargées avec Pillow, corrigées selon l'orientation EXIF, converties en RGB, redimensionnées à 128 × 128, puis converties en HSV et niveaux de gris.

| Descripteur | Information | Configuration | Dimension |
|---|---|---|---:|
| HSV | Distribution des couleurs | Histogramme conjoint 8 × 4 × 4 ; L1 | 128 |
| LBP | Motifs de texture locale | P=8, R=1, méthode uniform ; L1 | 10 |
| HOG | Gradients et contours | 9 orientations, cellules 8×8, blocs 2×2 ; L2-Hys | 8 100 |
| **Concaténation** | Couleur + texture + forme | Ordre HSV, LBP, HOG ; float32 | **8 238** |

HSV signifie Hue, Saturation, Value. LBP compare un pixel à ses voisins pour décrire les motifs locaux. HOG décrit les orientations des variations d'intensité dans des cellules et blocs.

Pour HOG : 128/8 = 16 cellules par axe ; 15 blocs par axe ; 36 valeurs par bloc. La dimension est donc 15 × 15 × 36 = 8 100.

L'export `artifacts/features.npz` contient les matrices séparées ainsi que leur concaténation. Les descripteurs restent séparés pour pouvoir apprendre leur pondération.

Résultats observés : **1 000 images extraites en 45,86 s**, archive de **44,05 Mio** et alignement des métadonnées vérifié.

## 5. Lot 2 — Apprentissage et optimisation

### 5.1 Standardisation et PCA

Les StandardScaler sont ajustés sur les 700 images Train. La PCA est ajustée sur HOG standardisé, uniquement avec Train, puis les trois blocs transformés sont normalisés L2.

| Bloc | Avant | Après |
|---|---:|---:|
| HSV | 128 | 128 |
| LBP | 10 | 10 |
| HOG | 8 100 | 128 |
| **Total** | **8 238** | **266** |

La réduction dimensionnelle globale est de **96,77 %**. La PCA conserve **58,88 % de la variance du HOG standardisé sur Train**. La variance conservée n'est pas une précision de recherche.

### 5.2 Optimisation des poids

Une recherche par grille (Grid Search) teste 66 combinaisons de poids de somme 1, par pas de 0,1, et compare aussi les poids égaux. La sélection maximise Precision@5 sur Validation (150 requêtes contre 700 images Train). Les poids sont figés avant Test.

| Descripteur | Poids initial | Poids optimisé |
|---|---:|---:|
| HSV | 1/3 | 10 % |
| LBP | 1/3 | 0 % |
| HOG | 1/3 | 90 % |

La fusion concatène les blocs normalisés multipliés par la racine carrée de leur poids, puis normalise L2 le vecteur fusionné. Pour des blocs unitaires non nuls, le produit scalaire des vecteurs fusionnés correspond à la somme pondérée des produits scalaires des blocs.

Sur Validation : Precision@5 passe de **34,93 % à 47,07 %**, soit **+12,13 points** (calcul à partir des scores non arrondis). LBP est calculé mais ne contribue pas au modèle final avec un poids nul ; cela ne signifie pas que LBP est inutile dans tous les datasets.

Le modèle contient les scalers, PCA, poids, dimension de sortie et variance expliquée. Il est enregistré dans `artifacts/model.joblib`. Les résultats de la recherche par grille sont dans `reports/weights_results.csv`.

## 6. Lot 3 — Moteur de recherche

1. Charger les caractéristiques et le modèle appris.
2. Construire l'index des 1 000 vecteurs fusionnés de 266 dimensions.
3. Pour chaque image requête, appliquer exactement le même pipeline d'extraction et de transformation.
4. Exclure les copies strictement identiques via SHA-256, y compris si le nom de fichier diffère.
5. Calculer les similarités cosinus (ordre décroissant) ou les distances euclidiennes (ordre croissant).
6. Retourner les Top-K images, catégories, scores, chemins et temps de recherche.

Sur des vecteurs unitaires, cosinus et distance euclidienne induisent théoriquement le même classement, hors égalités ou effets numériques. Un score de similarité n'est pas une probabilité.

Index obtenu : **1 000 × 266**, **0,93 Mio**. Il doit être reconstruit si le modèle ou les caractéristiques changent.

Exemple observé avec `Leopards/image_0188.jpg`, Top-5 et cosinus : cinq images de la catégorie Leopards, 999 candidates, temps d'une requête **106,75 ms**, hors chargement initial. Ce résultat concerne une seule image, pas l'ensemble Test.

## 7. Interface Streamlit

L'application propose un menu horizontal et quatre pages :

| Page | Fonctionnalités |
|---|---|
| Recherche | Import JPG/JPEG/PNG, aperçu, Top-K, cosinus/euclidienne, classement, temps de recherche, export CSV |
| Dataset | Galerie, recherche de catégorie, filtres Train/Validation/Test, pagination, statistiques |
| Analyse visuelle | Image requête conservée via session state, prétraitement, histogrammes HSV/LBP, visualisation HOG, PCA et fusion pondérée |
| Évaluation | Comparaison Precision@K, Recall@K, mAP@K, poids, variance PCA et résultats Grid Search |

Pour la page Analyse visuelle, importer d'abord une image dans Recherche. Elle sera réutilisée sans nouvel upload. Les histogrammes et résultats proviennent des traitements réels, pas d'un exemple fictif.


## Captures d'écran de VisualSearch

### 1. Recherche visuelle

![Interface Recherche](docs/screenshots/recherche.png)

### 2. Exploration du dataset

![Interface Dataset](docs/screenshots/dataset.png)

### 3. Analyse des caractéristiques visuelles

![Interface Analyse visuelle](docs/screenshots/analyse.png)

### 4. Évaluation des performances

![Interface Evaluation](docs/screenshots/evaluation.png)


## 8. Résultats expérimentaux

Protocole : 150 images Test en requêtes, galerie des 700 images Train ; une image est pertinente si son label correspond à celui de la requête. Les trois méthodes utilisent les mêmes requêtes et la même galerie.

### Précision et rappel

| Méthode | K | Precision@K | Recall@K | mAP@K |
|---|---:|---:|---:|---:|
| Baseline brute | 1 | 42,67 % | 1,52 % | 42,67 % |
| Baseline brute | 5 | 31,73 % | 5,67 % | 28,42 % |
| Baseline brute | 10 | 26,20 % | 9,36 % | 21,39 % |
| PCA + poids égaux | 1 | 44,67 % | 1,60 % | 44,67 % |
| PCA + poids égaux | 5 | 34,53 % | 6,17 % | 28,86 % |
| PCA + poids égaux | 10 | 30,93 % | 11,05 % | 23,39 % |
| **PCA + poids optimisés** | **1** | **64,67 %** | **2,31 %** | **64,67 %** |
| **PCA + poids optimisés** | **5** | **48,67 %** | **8,69 %** | **43,79 %** |
| **PCA + poids optimisés** | **10** | **41,93 %** | **14,98 %** | **35,45 %** |

La baseline utilise les vecteurs concaténés bruts normalisés L2, sans PCA ni optimisation des poids. Les deux méthodes apprises utilisent la standardisation et la PCA. Le gain de Precision@5 par rapport à la baseline est de **16,94 points** (différence des valeurs affichées, environ **53,4 %** en relatif). À Top-1, le gain est de 22 points.

### Interprétation des métriques

- Precision@K : nombre de résultats pertinents parmi K, divisé par K.
- Recall@K : nombre de pertinents retrouvés parmi K, divisé par le nombre total de pertinents dans la galerie.
- mAP@K : moyenne, pour toutes les requêtes, de la somme des précisions aux rangs pertinents jusqu'à K, divisée par min(K, nombre total de pertinents). Il ne s'agit pas ici d'une mAP calculée sur le classement complet.

Avec 28 images Train pertinentes par catégorie, le rappel maximal possible à K=5 est 5/28, soit 17,86 %. Le taux de réussite des tests logiciels (100 %) ne signifie pas une précision de recherche de 100 %.

## 9. Structure du projet

Arborescence des principaux fichiers réalisés (les fichiers de démonstration et de configuration locaux peuvent également être présents).

```text
VisualSearch/
├── README.md
├── requirements.txt
├── .gitignore
├── .streamlit/
│   └── config.toml            # Thème et configuration
├── app.py                     # Interface des quatre pages
├── configs/
│   └── feature_config.json    # Paramètres documentés du lot 1
├── data/
│   ├── raw/caltech-101/        # Images originales locales
│   ├── dataset/               # 1 000 images préparées, locales
│   └── manifest.csv           # Identifiant, chemin, classe, split
├── src/
│   ├── __init__.py
│   ├── features/
│   │   ├── __init__.py
│   │   ├── prepare_dataset.py # Sélection équilibrée et partitions
│   │   ├── preprocess.py      # Lecture, resize, RGB/HSV/GRAY
│   │   ├── hsv.py             # 128 caractéristiques
│   │   ├── lbp.py             # 10 caractéristiques
│   │   ├── hog.py             # 8 100 caractéristiques
│   │   ├── extract.py         # Pipeline et concaténation
│   │   └── export_features.py # Export des matrices NPZ
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train.py            # StandardScaler et PCA sur Train
│   │   ├── transform.py        # Transformation et fusion pondérée
│   │   ├── optimize_weights.py # Grid Search sur Validation
│   │   └── evaluate.py         # Évaluation sur Test
│   └── search/
│       ├── __init__.py
│       ├── build_index.py      # Index des vecteurs transformés
│       ├── similarity.py       # Cosinus, euclidienne, classement
│       └── search.py           # ImageSearchEngine
├── artifacts/
│   ├── features.npz           # Signatures des images
│   ├── model.joblib           # Modèle appris
│   └── index.npz              # Vecteurs et chemins
├── reports/
│   ├── metrics.csv            # Mesures Test
│   └── weights_results.csv    # Mesures Validation
├── docs/
│   └── contracts.md           # Interfaces techniques des lots
├── tests/
│   ├── test_features.py       # 12 tests
│   ├── test_training.py       # 14 tests
│   └── test_search.py         # 18 tests
├── demo_preprocess.py
├── demo_hsv.py
├── demo_lbp.py
└── demo_hog.py
```

## 10. Contrats techniques

| Contrat | Interface réalisée |
|---|---|
| C1 — Lot 1 → Lot 2 | `features.npz` et `manifest.csv`, en ordre identique |
| C2 — Lot 1 → Lot 3 | `extract_features(image_path)` → dict des signatures |
| C3 — Lot 2 → Lot 3 | `model.joblib` et `transform_features(features, model)` → matrice fusionnée |
| C4 — Lot 3 → Interface | `ImageSearchEngine.search(image_path, top_k=5, metric="cosine", split=None)` → dict de réponse |

### C1 — Données exportées

| Clé NPZ | Forme | Type |
|---|---|---|
| hsv | (1000, 128) | float32 |
| lbp | (1000, 10) | float32 |
| hog | (1000, 8100) | float32 |
| combined | (1000, 8238) | float32 |
| image_ids, labels, splits, relative_paths | (1000,) pour chaque clé | Unicode |

Colonnes du manifeste : `image_id, relative_path, label, split`. Les chemins sont relatifs à `data/dataset/`. Utiliser `np.load(..., allow_pickle=False)`.

### C2 / C3 — Transformations

```python
from src.features.extract import extract_features
from src.training.transform import load_model, transform_features

features = extract_features("data/dataset/Leopards/image_0188.jpg")
vector = transform_features(features, load_model())
print(features["combined"].shape)  # (8238,)
print(vector.shape)                # (1, 266)
```

C2 reçoit un **chemin d'image**, pas un tableau RGB. C3 utilise les transformations apprises puis retourne la représentation fusionnée. Charger uniquement un modèle Joblib de confiance.

### C4 — Exemple d'utilisation

```python
from src.search.search import ImageSearchEngine

engine = ImageSearchEngine()
response = engine.search(
    "data/dataset/Leopards/image_0188.jpg",
    top_k=5,
    metric="cosine",
)
for result in response["results"]:
    print(result["rank"], result["label"], result["score"])
```

La réponse contient notamment `results`, `query_path`, `metric`, `top_k`, `candidates` et `search_time_ms`. Un résultat contient rang, identifiant, label, split, chemins, score et métrique.

## 11. Installation et exécution

### Technologies

| Technologie | Rôle |
|---|---|
| Python 3.11.9 | Environnement testé |
| Pillow, OpenCV headless | Lecture et prétraitement |
| Scikit-image | LBP et HOG |
| NumPy, Pandas | Vecteurs, matrices, métadonnées |
| Scikit-learn, Joblib | StandardScaler, PCA, transformations et sauvegarde |
| Streamlit, streamlit-option-menu | Interface et menu |
| Plotly, Matplotlib | Graphiques et démonstrations |
| SciPy | Bibliothèque scientifique |
| Pytest | Tests automatiques |
| Git / GitHub | Versionnement |

### Installation (Windows PowerShell)

```powershell
git clone https://github.com/Maryem-M-c/VisualSearch.git
cd VisualSearch
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Réutiliser les artefacts existants

Le dépôt contient les artefacts du projet et le manifeste versionné, mais pas les images. Récupérer **exactement** les 1 000 images préparées, dans les chemins de `data/manifest.csv`, et les placer dans `data/dataset/`. Elles sont nécessaires au moteur, à la galerie et aux tests. Éviter de remplacer les artefacts avec des données différentes.

### Reproduire depuis le dataset brut (si nécessaire)

Télécharger la même archive Caltech-101 et l'extraire dans `data/raw/caltech-101/`, avec un dossier par catégorie. Vérifier que le manifeste reproduit correspond à la sélection attendue. Travailler sur une copie ou une branche dédiée si l'on souhaite conserver les résultats de référence.

```powershell
python -m src.features.prepare_dataset
python -m src.features.export_features
python -m src.training.train
python -m src.training.optimize_weights
python -m src.training.evaluate
python -m src.search.build_index
```

L'ordre est important : optimiser les poids avant l'évaluation et la création de l'index. Les versions des dépendances peuvent modifier les résultats numériques ; elles ne sont pas toutes figées dans le fichier d'installation initial.

### Lancer l'application

```powershell
python -m streamlit run app.py
```

Ouvrir http://localhost:8501.

## 12. Tests et validation

```powershell
python -m pytest tests/test_features.py tests/test_training.py tests/test_search.py -v
```

| Lot | Tests réussis |
|---|---:|
| Extraction | 12 / 12 |
| Apprentissage | 14 / 14 |
| Indexation et recherche | 18 / 18 |
| **Total** | **44 / 44** |

Dernière exécution documentée après fusion dans main : **44 passed in 27.25s** (19 décembre 2026). Les tests contrôlent les dimensions, la normalisation, les métadonnées, les métriques, le classement, l'exclusion de la requête et la cohérence des transformations. Les quatre interfaces ont également été vérifiées manuellement ; les 44 tests ne constituent pas des tests automatiques de l'interface graphique.

## 13. Limites et perspectives

- HSV, LBP et HOG sont des descripteurs classiques : ils restent sensibles au fond, à la pose, à l'éclairage et au redimensionnement.
- La pertinence mesurée est basée sur le label, et non sur une annotation humaine de ressemblance.
- Le poids LBP nul et le nombre de composantes PCA sont spécifiques à cette expérience.
- L'exclusion SHA-256 ne détecte pas toutes les variantes recadrées ou recompressées.
- Les résultats dépendent du sous-ensemble et du protocole ; ils ne sont pas extrapolables à toutes les images.
- Perspectives : tester davantage de composantes et de descripteurs sur Validation, comparer avec des embeddings CNN, mesurer la latence moyenne et étendre la galerie.

## 14. Organisation et équipe

Projet initialement organisé en trinôme : Maryem Mafrouz, Yassine Zairi, Saad Abouelfath.

| Lot | Répartition initiale | Branche | Livrable |
|---|---|---|---|
| 1 | Maryem | lot1-features | Dataset et caractéristiques |
| 2 | Yassine | lot2-training | Apprentissage et évaluation |
| 3 | Saad | lot3-search | Indexation et interface |



Branches intégrées dans `main` ; commits de référence :

- Lot 1 : `5c2fcbd`
- Lot 2 : `28f0353`
- Lot 3 et intégration : `7aac446`

## 15. Références

- Caltech-101, dataset public ; archive Kaggle utilisée lors de la préparation (Bikram Saha).
- Documentation Scikit-image : https://scikit-image.org/docs/stable/api/skimage.feature.html
- Documentation Scikit-learn — PCA : https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
- Dépôt : https://github.com/Maryem-M-c/VisualSearch
