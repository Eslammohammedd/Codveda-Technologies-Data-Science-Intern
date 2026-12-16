import nbformat as nbf


def create_notebook(filename, cells_content):
    nb = nbf.v4.new_notebook()
    cells = []
    for c in cells_content:
        if c['type'] == 'markdown':
            cells.append(nbf.v4.new_markdown_cell(c['source']))
        else:
            cells.append(nbf.v4.new_code_cell(c['source']))
    nb['cells'] = cells
    with open(filename, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)


nb_nlp = [
    {
        "type": "markdown",
        "source": (
            "# 📝 Natural Language Processing (NLP) - Text Classification\n"
            "**Task:** Classify text data into categories (e.g., sentiment analysis).  \n"
            "**Requirements:** Preprocess text, split before vectorization, use TF-IDF inside a `Pipeline`, "
            "train Logistic Regression / Naive Bayes, evaluate with precision/recall/f1.  \n"
            "**Tools:** `Python`, `nltk`, `scikit-learn`, `pandas`"
        ),
    },
    {
        "type": "code",
        "source": (
            "import pandas as pd\n"
            "import numpy as np\n"
            "from sklearn.model_selection import train_test_split\n"
            "from sklearn.feature_extraction.text import TfidfVectorizer\n"
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.naive_bayes import MultinomialNB\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay\n"
            "import matplotlib.pyplot as plt\n"
            "import warnings\n"
            "warnings.filterwarnings('ignore')\n\n"
            "# Load Data\n"
            "try:\n"
            "    df = pd.read_csv('data/sentiment_reviews.csv')\n"
            "    print('✅ Data loaded successfully')\n"
            "    text_col = 'Text'\n"
            "    label_col = 'Sentiment'\n"
            "except Exception:\n"
            "    # Fallback dummy data\n"
            "    df = pd.DataFrame({\n"
            "        'Text': ['Great product!', 'Terrible service', 'Okay experience', 'Loved it', 'Hated it', 'Good value'],\n"
            "        'Sentiment': ['Pos', 'Neg', 'Neu', 'Pos', 'Neg', 'Pos']\n"
            "    })\n"
            "    text_col, label_col = 'Text', 'Sentiment'\n\n"
            "# Clean data\n"
            "df = df.dropna(subset=[text_col, label_col])\n"
            "df[text_col] = df[text_col].astype(str)\n"
            "df[label_col] = df[label_col].astype(str).str.strip()\n"
            "display(df[[text_col, label_col]].head())"
        ),
    },
    {
        "type": "code",
        "source": (
            "# Split raw text BEFORE fitting TF-IDF to prevent data leakage\n"
            "X = df[text_col]\n"
            "y = df[label_col]\n"
            "stratify_target = y if y.value_counts().min() >= 2 else None\n\n"
            "X_train, X_test, y_train, y_test = train_test_split(\n"
            "    X, y, test_size=0.2, random_state=42, stratify=stratify_target\n"
            ")\n"
            "print(f'✅ Data split (leakage-free): Train {len(X_train)}, Test {len(X_test)}')"
        ),
    },
    {
        "type": "code",
        "source": (
            "# Train Leakage-Free Pipelines (TF-IDF vocabulary learned strictly on X_train)\n"
            "pipelines = {\n"
            "    'Naive Bayes': Pipeline([\n"
            "        ('tfidf', TfidfVectorizer(stop_words='english', max_features=1000)),\n"
            "        ('model', MultinomialNB()),\n"
            "    ]),\n"
            "    'Logistic Regression': Pipeline([\n"
            "        ('tfidf', TfidfVectorizer(stop_words='english', max_features=1000)),\n"
            "        ('model', LogisticRegression(max_iter=1000, random_state=42)),\n"
            "    ]),\n"
            "}\n\n"
            "for name, pipeline in pipelines.items():\n"
            "    pipeline.fit(X_train, y_train)\n"
            "    preds = pipeline.predict(X_test)\n"
            "    print(f'\\n--- {name} ---')\n"
            "    print(f'Accuracy: {accuracy_score(y_test, preds):.2f}')\n"
            "    print(classification_report(y_test, preds))"
        ),
    },
    {
        "type": "code",
        "source": (
            "# Plot Confusion Matrix for Best Pipeline (Logistic Regression)\n"
            "best_pipeline = pipelines['Logistic Regression']\n"
            "preds = best_pipeline.predict(X_test)\n\n"
            "cm = confusion_matrix(y_test, preds, labels=best_pipeline.classes_)\n"
            "disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=best_pipeline.classes_)\n"
            "fig, ax = plt.subplots(figsize=(8, 8))\n"
            "disp.plot(ax=ax, cmap='Blues', xticks_rotation='vertical')\n"
            "plt.title('Confusion Matrix - Logistic Regression Pipeline')\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
    },
]


if __name__ == '__main__':
    create_notebook('level_3_advanced/02_nlp_classification.ipynb', nb_nlp)
    print("NLP notebook fixed without TF-IDF leakage.")
