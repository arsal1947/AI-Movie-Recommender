# 🎬 CineMatch

An AI-powered hybrid movie recommendation system that combines Content-Based Filtering and Collaborative Filtering to suggest movies you'll love — built with SentenceTransformers, Scikit-learn, and Streamlit.

---

## 📌 Overview

CineMatch uses a **hybrid recommendation engine** built on the MovieLens 100K dataset. It combines two approaches: Content-Based Filtering using SentenceTransformer embeddings on movie genres, and Collaborative Filtering using TruncatedSVD on user rating patterns. Users can tune the balance between both approaches using a weight slider, and filter results by genre.

---

## ✨ Features

- 🎥 Search from the full MovieLens movie catalog
- 🤖 Hybrid recommendations (Content + Collaborative)
- ⚖️ Adjustable weight slider — tune between content and collaborative
- 🎭 Filter recommendations by genre
- 📊 Match score displayed as a percentage bar for each result
- 🎨 Custom cinematic dark UI design

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Frontend | Streamlit |
| Content-Based | SentenceTransformer `all-MiniLM-L6-v2` + Cosine Similarity |
| Collaborative | TruncatedSVD (50 components) + Cosine Similarity |
| Data | MovieLens 100K Dataset |
| Libraries | Pandas, NumPy, Scikit-learn |

---

## 📁 Project Structure

```
CineMatch/
│
├── app.py                  # Main Streamlit application
├── data/
│   ├── movies.csv          # MovieLens movies data
│   └── ratings.csv         # MovieLens ratings data
├── requirements.txt        # Python dependencies
├── .gitignore
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/arsal1947/Movie-Recommender.git
cd CineMatch
```

### 2. Download the dataset

Download the MovieLens 100K dataset from:
👉 https://grouplens.org/datasets/movielens/100k/

Place the following files inside a `data/` folder:
- `movies.csv`
- `ratings.csv`

### 3. Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the app
```bash
streamlit run app.py
```

---

## 🚀 How to Use

1. Select a movie you like from the dropdown
2. Optionally filter results by genre
3. Adjust the **Recommendation Weight** slider:
   - Slide left → more Collaborative (based on what similar users liked)
   - Slide right → more Content-Based (based on genre similarity)
4. Top 10 recommendations appear instantly with match scores

---

## 📦 Requirements

```
streamlit
pandas
numpy
scikit-learn
sentence-transformers
```

---

## 📊 Dataset

This project uses the **MovieLens 100K** dataset by GroupLens Research.

- 100,000 ratings from 943 users on 1,682 movies
- Download: https://grouplens.org/datasets/movielens/100k/

---

## 👤 Author

**Arsal** — AI/ML Student  
GitHub: [@arsal1947](https://github.com/arsal1947)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
