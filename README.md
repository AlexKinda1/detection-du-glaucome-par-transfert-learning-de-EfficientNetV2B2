# Détection du Glaucome - Projet de Deep Learning

Ce projet implémente un système de détection du glaucome en utilisant des techniques de **Transfer Learning** basées sur le modèle **EfficientNetV2B2**. Il est structuré de manière modulaire, professionnelle et prête pour la mise en production, incluant l'entraînement, l'évaluation (avec explicabilité) et le déploiement via une API.

## 🏗️ Architecture du Projet

Voici l'organisation détaillée du code source et des ressources :

```text
glaucoma_detection_project/
├── .github/
│   └── workflows/
│       ├── ci.yml                 # Intégration Continue (tests, formatage du code)
│       └── cd.yml                 # Déploiement Continu (ex: création d'image Docker)
├── data/                          # Dossier ignoré par Git (à versionner avec DVC)
│   ├── raw/                       # Fichiers bruts immuables (images fond d'œil, Labels.csv)
│   └── processed/                 # Fichiers prétraités (images redimensionnées, augmentées)
├── docs/                          # Documentation du projet (ex: MkDocs)
├── models/                        # Modèles entraînés (poids, ex: best_model.h5 ou .keras)
├── notebooks/                     # Réservé STRICTEMENT à l'exploration et aux rapports
│   ├── 01_eda_glaucoma.ipynb      # Votre phase 1 : Exploration des données
│   └── 02_error_analysis.ipynb    # Analyse des faux positifs/négatifs post-entraînement
├── src/                           # Code source principal (Cœur modulaire du projet)
│   ├── __init__.py
│   ├── config.py                  # Hyperparamètres centralisés, chemins d'accès (ou YAML)
│   ├── data/
│   ├── │   ├── __init__.py
│   ├── │   ├── dataset_loader.py  # Scripts pour charger les données (ex: tf.data.Dataset)
│   ├── │   └── preprocessing.py   # Logique de recadrage, normalisation, data augmentation
│   ├── models/
│   ├── │   ├── __init__.py
│   ├── │   └── efficientnet_builder.py # Instanciation du modèle de Transfer Learning et sa "Head"
│   ├── training/
│   ├── │   ├── __init__.py
│   ├── │   ├── train.py           # Boucle d'entraînement propre (sans définir le modèle ici)
│   ├── │   └── callbacks.py       # EarlyStopping, Checkpoints, MLflow/TensorBoard loggers
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py             # Calcul ROC-AUC, F1-Score, Matrice de confusion
│       └── gradcam.py             # Explicabilité (indispensable en santé pour voir où l'IA regarde)
├── tests/                         # Tests automatisés (Pytest) pour valider votre code
│   ├── test_data.py               # Ex: vérifie qu'aucune fuite de données n'existe (Data Leakage)
│   └── test_model.py              # Ex: vérifie que le modèle compile et recrache la bonne dimension
├── deploy/                        # Logique de mise en production
│   ├── app.py                     # API d'inférence (ex: FastAPI) pour interroger le modèle
│   └── Dockerfile                 # Conteneurisation de l'API pour un déploiement agnostique
├── scripts/                       # Points d'entrée (Entrypoints)
│   ├── train_pipeline.py          # Script global qui orchestre src/ (run de bout en bout)
│   └── inference.py               # Script pour tester une seule image rapidement
├── .dockerignore
├── .gitignore                     # Ignorer les .csv, .jpg, /models/, __pycache__, etc.
├── Makefile                       # Raccourcis pour développeurs (ex: 'make train', 'make test')
├── requirements.txt               # Dépendances (TensorFlow, FastAPI, Pandas...)
└── README.md                      # Page d'accueil GitHub (Contexte, setup, run)
```

## 🚀 Installation & Setup

1. **Créer et activer l'environnement virtuel :**
   ```bash
   python -m venv .venv
   
   # Sur Windows :
   .venv\Scripts\activate
   # Sur macOS/Linux :
   # source .venv/bin/activate
   ```

2. **Installer les dépendances :**
   ```bash
   pip install -r requirements.txt
   ```

## 🛠️ Utilisation (Commandes Make)

Des commandes rapides sont disponibles via le `Makefile` pour faciliter le développement :

- `make train` : Lancer le pipeline d'entraînement complet.
- `make test` : Exécuter la suite de tests unitaires (via Pytest).
- `make serve` : Démarrer l'API d'inférence (FastAPI) pour tester les prédictions.

## 🩺 Objectif Médical et Explicabilité

Ce projet applique les bonnes pratiques d'apprentissage profond pour l'imagerie médicale :
- **Modèle robuste** grâce à EfficientNetV2B2.
- **Transparence algorithmique** avec la méthode *Grad-CAM*, permettant aux ophtalmologues et professionnels de santé d'interpréter visuellement les zones qui ont motivé la décision de l'IA.
- **Qualité de code** contrôlée via des tests continus et une séparation nette entre préparation des données, modélisation et déploiement.
