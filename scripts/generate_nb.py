import nbformat as nbf
import os

nb = nbf.v4.new_notebook()

cells_content = [
    {"type": "markdown", "source": "# 🧹 Data Cleaning & Preprocessing Pipeline\n**Task:** Clean the Iris dataset and prepare it for modeling  \n**Requirements:** Handle missing values, outlier detection, encoding, standardization  \n**Tools:** `pandas`, `scikit-learn`, `numpy`"},
    {"type": "code", "source": "import pandas as pd\nimport numpy as np\nfrom sklearn.impute import SimpleImputer\nfrom sklearn.preprocessing import StandardScaler, LabelEncoder\nfrom scipy import stats\nimport os\n\n# Load the dataset\ndata_path = 'data/iris.csv'\ndf = pd.read_csv(data_path)\n\nprint('✅ Dataset loaded successfully')\nprint(f'📊 Shape: {df.shape}')\ndf.head()"},
    {"type": "code", "source": "# Basic dataset information\nprint('📋 Column Info and Data Types:')\ndf.info()\nprint('\\n🔍 Descriptive Statistics:')\ndf.describe()\nprint('\\n⚠️ Missing Values per Column:')\nprint(df.isnull().sum())"},
    {"type": "code", "source": "# Create a working copy without modifying the original DataFrame\ndf_clean = df.copy()\n\n# Use SimpleImputer to handle missing values (median for numeric, most frequent for categorical)\nnum_cols = df_clean.select_dtypes(include='number').columns\ncat_cols = df_clean.select_dtypes(include='object').columns\n\nnum_imputer = SimpleImputer(strategy='median')\ncat_imputer = SimpleImputer(strategy='most_frequent')\n\ndf_clean[num_cols] = num_imputer.fit_transform(df_clean[num_cols])\ndf_clean[cat_cols] = cat_imputer.fit_transform(df_clean[cat_cols])\n\nprint('✅ Missing values handled successfully')"},
    {"type": "code", "source": "# Use the IQR (Interquartile Range) method for outlier detection\ndef cap_outliers(df, cols):\n    for col in cols:\n        Q1 = df[col].quantile(0.25)\n        Q3 = df[col].quantile(0.75)\n        IQR = Q3 - Q1\n        lower_bound = Q1 - 1.5 * IQR\n        upper_bound = Q3 + 1.5 * IQR\n        # Clip values outside the bounds to the nearest boundary\n        df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)\n    return df\n\ndf_clean = cap_outliers(df_clean, num_cols)\nprint('✅ Outliers capped using the IQR method')"},
    {"type": "code", "source": "# Encode categorical variables from text to numeric\ncat_col = df_clean.select_dtypes(include='object').columns\nif len(cat_col) > 0:\n    col = cat_col[0]\n    le = LabelEncoder()\n    df_clean[col + '_encoded'] = le.fit_transform(df_clean[col])\n    mapping = dict(zip(le.classes_, le.transform(le.classes_)))\n    print(f'🔤 Label encoding mapping: {mapping}')\n    print(f'✅ Successfully encoded column: {col}')\nelse:\n    print('No categorical columns found to encode')"},
    {"type": "code", "source": "# Apply standardization to numeric features only\nscaler = StandardScaler()\ndf_clean[num_cols] = scaler.fit_transform(df_clean[num_cols])\n\nprint('✅ StandardScaler applied to numeric features')\ndf_clean.head()"},
    {"type": "code", "source": "# Save the cleaned dataset\noutput_path = 'outputs/cleaned_iris.csv'\nos.makedirs('outputs', exist_ok=True)\ndf_clean.to_csv(output_path, index=False)\n\nprint(f'💾 Cleaned dataset saved to: {output_path}')\nprint('\\n✅ Final Verification:')\nprint(df_clean.isnull().sum().sum(), 'remaining missing values')\nprint('📦 Final Columns:', df_clean.columns.tolist())"}
]

cells = []
for c in cells_content:
    if c['type'] == 'markdown':
        cells.append(nbf.v4.new_markdown_cell(c['source']))
    else:
        cells.append(nbf.v4.new_code_cell(c['source']))

nb['cells'] = cells

with open('level_1_basic/01_data_cleaning.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
