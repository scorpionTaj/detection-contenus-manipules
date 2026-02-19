# 🛡️ AI Guard — Détection de Contenus Manipulés sur les Réseaux Sociaux

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![CLIP](https://img.shields.io/badge/OpenAI-CLIP-412991?style=for-the-badge&logo=openai&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-000000?style=for-the-badge&logo=flask&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**Détection automatique de fake news et contenus manipulés en combinant analyse textuelle et visuelle via IA multimodale.**

[Démarrage Rapide](#-démarrage-rapide) · [Architecture](#-architecture) · [Utilisation](#-utilisation) · [Dataset](#-dataset)

</div>

---

## 📋 Description

Ce projet utilise une approche d'**Intelligence Artificielle multimodale** pour détecter les contenus manipulés (fake news) sur les réseaux sociaux. En combinant l'analyse simultanée du **texte** et de l'**image** d'une publication, le modèle peut identifier les incohérences caractéristiques de la désinformation.

Le système est basé sur **CLIP (Contrastive Language-Image Pre-training)** d'OpenAI, fine-tuné sur le dataset **Fakeddit** pour la tâche de classification binaire REAL/FAKE.

### Fonctionnalités principales

- 🔍 **Analyse multimodale** — Combine texte et image pour une détection robuste
- ⚡ **Temps réel** — Prédiction instantanée via une interface web élégante
- 🎨 **Interface moderne** — Design dark/light responsive avec animations
- 📊 **Score de confiance** — Probabilités détaillées pour chaque classe
- 🖼️ **Drag & Drop** — Upload d'images par glisser-déposer
- 🌐 **API REST** — Endpoint `/predict` pour intégration externe

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────┐
│              Publication                 │
│         (Texte + Image)                  │
└──────────────┬──────────────────────────┘
               │
       ┌───────▼───────┐
       │  CLIP Encoder  │
       │  ViT-Base/32   │
       └───────┬───────┘
               │
    ┌──────────┴──────────┐
    │                     │
┌───▼───┐           ┌────▼────┐
│ Text  │           │  Image  │
│Embed  │           │  Embed  │
│ (512) │           │  (512)  │
└───┬───┘           └────┬────┘
    │                    │
    └────────┬───────────┘
             │
     ┌───────▼───────┐
     │  Concat [1024] │
     └───────┬───────┘
             │
     ┌───────▼───────┐
     │   MLP Head     │
     │ 1024→512→1     │
     │ ReLU + Dropout │
     └───────┬───────┘
             │
     ┌───────▼───────┐
     │   Sigmoid      │
     │  REAL / FAKE   │
     └───────────────┘
```

### Stratégie d'entraînement

- **Partial Unfreezing** : Seules les couches de projection et la dernière couche du transformer sont dégelées
- **Optimizer** : AdamW avec weight decay (1e-4)
- **Scheduler** : Linear warmup
- **Loss** : BCEWithLogitsLoss
- **Dropout** : 0.4 pour éviter l'overfitting

---

## 🚀 Démarrage Rapide

### Prérequis

- Python 3.9+
- pip
- (Optionnel) GPU CUDA pour l'inférence accélérée

### Installation

```bash
# 1. Cloner le projet
git clone https://github.com/scorpionTaj/detection-contenus-manipules.git
cd detection-contenus-manipules

# 2. Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 3. Installer les dépendances
pip install -r requirements.txt
```

### Lancer l'application

```bash
# S'assurer que model_final.pth est à la racine du projet
cd app
python app.py
```

L'application sera accessible sur **http://localhost:5000**

---

## 💻 Utilisation

### Interface Web

1. Ouvrez http://localhost:5000 dans votre navigateur
2. Saisissez le texte de la publication à analyser
3. (Optionnel) Uploadez une image associée via drag & drop
4. Cliquez sur **"Analyser le contenu"**
5. Consultez le verdict avec le score de confiance

### API REST

```bash
# Analyse texte seul
curl -X POST http://localhost:5000/predict \
  -F "text=Alien spaceships land in Times Square!"

# Analyse texte + image
curl -X POST http://localhost:5000/predict \
  -F "text=Breaking news headline" \
  -F "image=@photo.jpg"
```

**Réponse JSON :**

```json
{
  "label": "FAKE",
  "confidence": 87.32,
  "fake_prob": 87.32,
  "real_prob": 12.68,
  "image_url": "/static/uploads/abc123.jpg"
}
```

---

## 📂 Structure du Projet

```
.
├── app/
│   ├── app.py                  # Serveur Flask
│   ├── model.py                # Architecture du modèle
│   ├── templates/
│   │   └── index.html          # Interface web
│   └── static/
│       ├── css/
│       │   └── style.css       # Styles (dark/light theme)
│       ├── js/
│       │   └── main.js         # Logique frontend
│       └── uploads/            # Images uploadées (auto-créé)
├── dl-projet-final-version.ipynb  # Notebook d'entraînement
├── model_final.pth             # Poids du modèle entraîné
├── requirements.txt            # Dépendances Python
├── LICENSE                     # Licence MIT
└── README.md                   # Ce fichier
```

---

## 📊 Dataset

Le modèle a été entraîné sur :

- **[Fakeddit](https://www.kaggle.com/datasets/vanshikavmittal/fakeddit-dataset)** — Dataset multimodal de fake news provenant de Reddit avec des images et métadonnées
- **[News Category Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset)** — Dataset complémentaire pour la diversité des données

### Prétraitement

- Suppression des doublons (`drop_duplicates` sur ID)
- Suppression des valeurs nulles (`dropna` sur colonnes critiques)
- Classification binaire : `2_way_label` (0 = Real, 1 = Fake)
- Split 80/20 train/validation

---

## 🔧 Technologies

| Composant        | Technologie               |
| ---------------- | ------------------------- |
| **Backbone**     | CLIP ViT-Base/32 (OpenAI) |
| **Framework DL** | PyTorch 2.0+              |
| **NLP/Vision**   | Hugging Face Transformers |
| **Backend**      | Flask 3.0                 |
| **Frontend**     | HTML5, CSS3, Vanilla JS   |
| **Icons**        | Lucide Icons              |
| **Fonts**        | Inter, JetBrains Mono     |

---

## 👥 Auteurs

Projet réalisé dans le cadre du cours de **Deep Learning** — Master SDIA, Semestre 3 (2025/2026).

---

## 📄 Licence

Ce projet est sous licence **MIT**. Voir le fichier [LICENSE](LICENSE) pour plus de détails.
