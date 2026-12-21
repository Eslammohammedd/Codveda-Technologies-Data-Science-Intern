import nbformat as nbf
import os

nb = nbf.v4.new_notebook()

cells_content = [
    {"type": "markdown", "source": "# 📊 Exploratory Data Analysis (EDA)\n**Task:** Explore the cleaned Iris dataset and understand relationships between variables  \n**Tools:** `pandas`, `matplotlib`, `seaborn`"},
    {"type": "code", "source": "import pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nimport warnings\nwarnings.filterwarnings('ignore')\n\n# Configure plot style\nsns.set_theme(style='whitegrid', palette='muted')\n\n# Load cleaned dataset\ndata_path = 'outputs/cleaned_iris.csv'\n\ntry:\n    df = pd.read_csv(data_path)\n    print('✅ Cleaned dataset loaded successfully')\nexcept FileNotFoundError:\n    print('⚠️ Cleaned dataset not found. Loading raw dataset as a temporary fallback.')\n    df = pd.read_csv('data/iris.csv')\n\ndf.head()"},
    {"type": "markdown", "source": "## 1. Descriptive Statistics"},
    {"type": "code", "source": "print('📋 Dataset Overview:')\ndf.info()\nprint('\\n🔍 Descriptive Statistics for Numerical Variables:')\ndisplay(df.describe())"},
    {"type": "markdown", "source": "## 2. Univariate Analysis"},
    {"type": "code", "source": "# Plot distributions for all numerical variables\nnum_cols = df.select_dtypes(include='number').columns\n\nplt.figure(figsize=(12, 8))\nfor i, col in enumerate(num_cols, 1):\n    plt.subplot(2, 3, i)\n    sns.histplot(df[col], kde=True, bins=20)\n    plt.title(f'Distribution of {col}')\n    plt.xlabel('')\n    plt.ylabel('')\n\nplt.tight_layout()\nplt.show()"},
    {"type": "markdown", "source": "## 3. Bivariate Analysis\nCompare numerical variables across categories (species)."},
    {"type": "code", "source": "cat_col = 'species_encoded' if 'species_encoded' in df.columns else ('species' if 'species' in df.columns else None)\n\nif cat_col:\n    plt.figure(figsize=(12, 8))\n    for i, col in enumerate([c for c in num_cols if c != cat_col], 1):\n        plt.subplot(2, 2, i)\n        sns.boxplot(x=cat_col, y=col, data=df)\n        plt.title(f'{col} by Species')\n    plt.tight_layout()\n    plt.show()\nelse:\n    print('⚠️ No categorical column available for plotting')"},
    {"type": "markdown", "source": "## 4. Multivariate Analysis\nUse Pairplot and Heatmap to uncover correlations."},
    {"type": "code", "source": "# Correlation Matrix\ncorr_matrix = df.select_dtypes(include='number').corr()\n\nplt.figure(figsize=(8, 6))\nsns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, square=True)\nplt.title('Correlation Heatmap')\nplt.show()"},
    {"type": "code", "source": "# Pairplot\nif cat_col:\n    sns.pairplot(df, hue=cat_col, diag_kind='kde')\nelse:\n    sns.pairplot(df, diag_kind='kde')\nplt.suptitle('Relationships Between Variables (Pairplot)', y=1.02)\nplt.show()"},
    {"type": "markdown", "source": "## 💡 Key EDA Insights:\n1. **Correlation:** Strong positive correlation between key features (e.g., petal length and petal width).\n2. **Distributions:** Some variables exhibit normal distributions, while others show bimodal peaks indicating distinct clusters.\n3. **Class Separability:** Features such as petal length clearly separate the different species classes."}
]

cells = []
for c in cells_content:
    if c['type'] == 'markdown':
        cells.append(nbf.v4.new_markdown_cell(c['source']))
    else:
        cells.append(nbf.v4.new_code_cell(c['source']))

nb['cells'] = cells

with open('level_1_basic/02_eda.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
