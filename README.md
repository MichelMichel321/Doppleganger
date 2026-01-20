# Doppleganger – Deep Learning Face Similarity
---

## Description

Avant de commencer, assurez-vous d’avoir installé :
En s’appuyant sur des datasets comme MovieLens ou Amazon Reviews, les étudiants implémenteront un modèle de filtrage collaboratif ou basé sur contenu pour fournir des suggestions personnalisées. Une interface web affichera les recommandations pour un utilisateur donné, recueillant ainsi un feedback potentiel. Une démonstration permettra d’illustrer l’expérience utilisateur en conditions réelles.
  


---

## 📌 Prérequis

Avant de commencer, assurez-vous d’avoir installé :

* Python
* Git

## 📥 Cloner le projet

```bash
git clone https://github.com/MichelMichel321/Doppleganger.git
cd Doppleganger
```

---

## 📂 Téléchargement des datasets

### 1️⃣ LFW – Labeled Faces in the Wild (obligatoire)

Dataset de visages humains utilisé pour la comparaison.

* Page officielle :
  [https://vis-www.cs.umass.edu/lfw/](https://vis-www.cs.umass.edu/lfw/)

* Lien direct (recommandé) :
  [http://vis-www.cs.umass.edu/lfw/lfw-deepfunneled.tgz](http://vis-www.cs.umass.edu/lfw/lfw-deepfunneled.tgz)

---

### 2️⃣ Anime Characters Dataset (optionnel)

Dataset utilisé uniquement pour tester la partie **Doppleganger animé**.

* Kaggle – Anime Face Dataset :
  [https://www.kaggle.com/datasets/splcher/animefacedataset](https://www.kaggle.com/datasets/splcher/animefacedataset)

⚠️ Vous devez être connecté à Kaggle pour pouvoir télécharger ce dataset.

---

## 📁 Organisation des données

À la racine du projet, créez un dossier `data` et placez-y les datasets téléchargés.

Structure attendue :

```
Doppleganger/
│── data/
│   │── lfw/
│   │── anime_characters/    # optionnel
│── streamlit_app/
│── build_database.py
│── build_anime_database.py
│── requirements.txt
│── README.md
```

---

## 🧪 Création de l’environnement virtuel

### Création

```bash
python -m venv venv
```

### Activation (Windows)

```bash
venv\Scripts\activate
```

Une fois activé, `(venv)` doit apparaître dans le terminal.

---

## 📦 Installation des dépendances

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🗄️ Construction des bases de données

### Base de données LFW (obligatoire)

```bash
python build_database.py
```

Cette étape prépare les embeddings des visages humains.

---

### Base de données Anime (optionnelle)

```bash
python build_anime_database.py
```

À exécuter uniquement si vous souhaitez tester la version **animé** du projet.

---

## 🚀 Lancement de l’application Streamlit

Une fois les bases construites, lancez l’interface :

```bash
streamlit run .\streamlit_app\app.py
```

L’application s’ouvrira automatiquement dans votre navigateur.

---

## 🎯 Fonctionnalités

* Upload d’une image
* Recherche de visages similaires (humains)
* Mode **Doppleganger animé** (optionnel)
* Interface simple via Streamlit

---

## ⚠️ Problèmes courants

* **Module introuvable** : vérifier que l’environnement virtuel est activé
* **Erreur de chemin** : vérifier que le dossier `data/` est bien à la racine
* **Streamlit ne démarre pas** :

  ```bash
  streamlit --version
  ```

---

## 👤 Auteur

* GitHub : [https://github.com/MichelMichel321](https://github.com/MichelMichel321)

---

🚀 *Projet Doppleganger – Deep Learning & Face Similarity*

---
