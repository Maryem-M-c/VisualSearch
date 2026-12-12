# VisualSearch — Contrats d'intégration du Lot 1

**Responsable :** Maryem Mafrouz

**Branche :** `lot1-features`

## Contrat C1 — Maryem vers Yassine

### Objectif

Fournir les caractéristiques visuelles extraites du dataset pour l'apprentissage, la réduction dimensionnelle et l'optimisation des poids de fusion.

### Fichiers livrés

- `artifacts/features.npz`
- `data/manifest.csv`

### Structure de features.npz

| Clé | Dimension | Type |
|---|---|---|
| hsv | (1000, 128) | float32 |
| lbp | (1000, 10) | float32 |
| hog | (1000, 8100) | float32 |
| combined | (1000, 8238) | float32 |
| image_ids | (1000,) | string |
| labels | (1000,) | string |
| splits | (1000,) | string |
| relative_paths | (1000,) | string |

### Structure du manifeste

Colonnes : image_id, relative_path, label, split.

Chaque ligne des matrices correspond à la même ligne du manifeste.

### Répartition du dataset

- Train : 700 images.
- Validation : 150 images.
- Test : 150 images.
- 25 catégories, avec 40 images par catégorie.

### Règles d'intégration

La PCA et les transformations apprises doivent être ajustées uniquement sur Train. Les hyperparamètres et poids de fusion doivent être optimisés sur Validation. Test est réservé à l'évaluation finale.

Les trois descripteurs doivent pouvoir être normalisés et pondérés séparément.

## Contrat C2 — Maryem vers Saad

### Objectif

Fournir une fonction commune d'extraction des caractéristiques pour les images du dataset et les images soumises par les utilisateurs.

### Module

`src/features/extract.py`

### Fonction

`extract_features(image_path)`

Entrée : chemin d'une image valide.

Sortie : dictionnaire contenant :

- hsv : vecteur de 128 valeurs.
- lbp : vecteur de 10 valeurs.
- hog : vecteur de 8 100 valeurs.
- combined : vecteur de 8 238 valeurs.

Toutes les caractéristiques sont de type float32.

### Configuration

| Paramètre | Valeur |
|---|---|
| Taille des images | 128 × 128 |
| HSV bins | 8 × 4 × 4 |
| LBP points | 8 |
| LBP radius | 1 |
| LBP method | uniform |
| HOG orientations | 9 |
| HOG pixels per cell | 8 × 8 |
| HOG cells per block | 2 × 2 |
| HOG normalization | L2-Hys |

### Règles d'intégration

Le moteur de recherche doit utiliser la même fonction d'extraction pour les images indexées et les images requêtes.

Les transformations apprises dans le lot 2 doivent également être appliquées de manière identique.

Les chemins du manifeste sont relatifs au dossier `data/dataset/`.

## Résultats de validation

| Indicateur | Résultat |
|---|---|
| Images traitées | 1 000 |
| Caractéristiques par image | 8 238 |
| Temps total d'extraction | 45,86 secondes |
| Taille de features.npz | 44,05 Mio |
| Tests réussis | 12/12 |
| Temps des tests | 5,09 secondes |
| Alignement du manifeste | Validé |
| Cohérence Offline / Online | Validée sur les échantillons testés |

Les résultats de recherche Precision@K, Recall@K et mAP seront mesurés dans le lot 2.