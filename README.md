# 🎵 Multiclass Music Genre Classification from Song Lyrics using NLP

An end-to-end Natural Language Processing (NLP) and Machine Learning web application that predicts the musical genre of a song from its lyrics across **6 distinct categories**: **Pop**, **Rap**, **Rock**, **Latin**, **R&B**, and **EDM**.

> **Live Web Application:** [Open Streamlit App](https://your-app-name.streamlit.app) *(Replace with your Streamlit Community Cloud URL)*

---

## 📌 Project Overview

Music streaming platforms rely heavily on automated content tagging and recommendation pipelines. While audio signal features are commonly used, song lyrics carry rich semantic, rhythmic, and thematic cues that distinguish musical genres.

This project implements a complete multiclass text classification workflow:
1. **Data Exploration & Cleaning:** Inspecting missing records, filtering language consistency, removing duplicate lyrics, and analyzing class balance.
2. **NLP Preprocessing Pipeline:** Lowercasing, regex noise/tag stripping, tokenization, domain-aware stopword filtering, and WordNet lemmatization.
3. **Feature Representation:** Sublinear TF-IDF vectorization with unigrams and bigrams (`ngram_range=(1, 2)`).
4. **Model Benchmarking:** Training and evaluating four supervised classifiers (**Logistic Regression**, **Support Vector Machine**, **Multinomial Naive Bayes**, and **Decision Tree**) using Accuracy, Weighted Precision, Weighted Recall, Weighted F1-Score, and a Confusion Matrix.
5. **Model Serialization & Web Deployment:** Saving the top-performing classifier and vectorizer via `joblib` and deploying an interactive Streamlit interface with real-time confidence scores.

---

## 📊 Dataset Information

* **Dataset Name:** Audio Features and Lyrics of Spotify Songs
* **Source:** [Kaggle Dataset Link](https://www.kaggle.com/datasets/imuhammad/audio-features-and-lyrics-of-spotify-songs)
* **Input Feature (`X`):** `lyrics` — Raw English song lyrics text.
* **Target Variable (`y`):** `playlist_genre` — 6 distinct classes (`pop`, `rap`, `rock`, `latin`, `r&b`, `edm`).
* **Sample Size:** 18,000+ raw tracks filtered to clean, unique English lyrics (exceeding the 500-sample and 3-class minimum project requirements).

---

## ⚙️ NLP Preprocessing & Feature Extraction

Raw lyrics contain structural labels (e.g., `[Chorus]`, `[Verse 1]`), punctuation, and repetitive vocalizations that add noise. Each song undergoes the following transformations before vectorization:

| Step | Technique | Purpose |
| :--- | :--- | :--- |
| **1** | **Lowercasing** | Ensures consistent token matching regardless of capitalization. |
| **2** | **Regex Cleaning** | Strips bracketed song tags (`[Chorus]`), URLs, numbers, and punctuation. |
| **3** | **Tokenization** | Splits cleaned strings into individual word tokens. |
| **4** | **Stopword Removal** | Removes standard English stopwords plus lyric fillers (`yeah`, `ooh`, `la`, `verse`). |
| **5** | **WordNet Lemmatization** | Reduces inflected words (`dancing` $\rightarrow$ `dance`) to valid dictionary root forms. |
| **6** | **TF-IDF (`1,2`-grams)** | Extracts top 12,000 unigram and bigram features with sublinear term-frequency scaling. |

---

## 📈 Model Evaluation & Comparison

All four classifiers were trained on a stratified **80% / 20% train-test split** using identical TF-IDF features:

| Model | Evaluation Metrics Tracked | Notes |
| :--- | :--- | :--- |
| **Logistic Regression** | Accuracy, Precision, Recall, F1-Score | Strong linear baseline with calibrated multiclass probabilities |
| **Support Vector Machine (LinearSVC)** | Accuracy, Precision, Recall, F1-Score | High-dimensional margin classifier wrapped with `CalibratedClassifierCV` |
| **Multinomial Naive Bayes** | Accuracy, Precision, Recall, F1-Score | Fast probabilistic baseline for sparse text features |
| **Decision Tree Classifier** | Accuracy, Precision, Recall, F1-Score | Non-linear tree baseline (`max_depth=35`) |

*(See `Spotify_Lyrics_Classification.ipynb` and `confusion_matrix.png` in this repository for exact run scores and per-class breakdowns.)*

---

## 📂 Repository Structure

```text
spotify-lyrics-genre-classifier/
├── app.py                                 # Streamlit web application
├── Spotify_Lyrics_Classification.ipynb    # Full explainable EDA, training & evaluation notebook
├── best_model.pkl                         # Serialized best-performing classifier
├── tfidf_vectorizer.pkl                   # Fitted TF-IDF vectorizer
├── confusion_matrix.png                   # Confusion matrix heatmap of the selected model
├── class_distribution.png                 # Genre sample distribution chart
├── requirements.txt                       # Python dependencies for deployment
└── README.md                              # Project documentation
