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


nb2_1 = [
    {
        "type": "markdown",
        "source": (
            "# 📈 Predictive Modeling (Regression)\n"
            "**Task:** Build and evaluate regression models to predict house prices.  \n"
            "**Requirements:** Split before preprocessing, use `Pipeline` with imputation/scaling, "
            "train Linear Regression, Decision Trees, and Random Forest, and evaluate using RMSE, MSE, MAE, and R-squared.  \n"
            "**Tools:** `pandas`, `scikit-learn`, `matplotlib`"
        ),
    },
    {
        "type": "code",
        "source": (
            "import pandas as pd\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "from sklearn.model_selection import train_test_split\n"
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.impute import SimpleImputer\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.linear_model import LinearRegression\n"
            "from sklearn.tree import DecisionTreeRegressor\n"
            "from sklearn.ensemble import RandomForestRegressor\n"
            "from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\n\n"
            "# Load Data (Handling whitespace delimiter and no header)\n"
            "try:\n"
            "    df = pd.read_csv('data/house_prices.csv', sep='\\\\s+', header=None)\n"
            "    print('✅ Data loaded successfully')\n"
            "except Exception:\n"
            "    df = pd.read_csv('data/house_prices.csv')\n\n"
            "df.head()"
        ),
    },
    {
        "type": "code",
        "source": (
            "# Keep numeric columns and split BEFORE imputation or scaling (zero leakage)\n"
            "df_num = df.select_dtypes(include='number').copy()\n"
            "target_col = df_num.columns[-1]\n"
            "df_num = df_num.dropna(subset=[target_col])\n"
            "print(f'🎯 Target Column Identified: {target_col}')\n\n"
            "X = df_num.drop(columns=[target_col])\n"
            "y = df_num[target_col]\n\n"
            "X_train, X_test, y_train, y_test = train_test_split(\n"
            "    X, y, test_size=0.2, random_state=42\n"
            ")\n"
            "print(f'✅ Data split (leakage-free): Train {X_train.shape}, Test {X_test.shape}')"
        ),
    },
    {
        "type": "code",
        "source": (
            "# Model Training & Evaluation using leakage-free Pipelines\n"
            "models = {\n"
            "    'Linear Regression': LinearRegression(),\n"
            "    'Decision Tree': DecisionTreeRegressor(random_state=42),\n"
            "    'Random Forest': RandomForestRegressor(random_state=42, n_estimators=100),\n"
            "}\n\n"
            "pipelines = {}\n"
            "results = []\n\n"
            "for name, estimator in models.items():\n"
            "    pipe = Pipeline([\n"
            "        ('imputer', SimpleImputer(strategy='median')),\n"
            "        ('scaler', StandardScaler()),\n"
            "        ('model', estimator),\n"
            "    ])\n"
            "    pipe.fit(X_train, y_train)\n"
            "    predictions = pipe.predict(X_test)\n"
            "    mse = mean_squared_error(y_test, predictions)\n"
            "    rmse = float(np.sqrt(mse))\n"
            "    mae = mean_absolute_error(y_test, predictions)\n"
            "    r2 = r2_score(y_test, predictions)\n"
            "    pipelines[name] = pipe\n"
            "    results.append({'Model': name, 'RMSE': rmse, 'MAE': mae, 'MSE': mse, 'R2 Score': r2})\n\n"
            "results_df = pd.DataFrame(results).sort_values(by='R2 Score', ascending=False)\n"
            "display(results_df)"
        ),
    },
    {
        "type": "code",
        "source": (
            "# Visualize Best Pipeline Predictions\n"
            "best_model_name = results_df.iloc[0]['Model']\n"
            "best_pipeline = pipelines[best_model_name]\n"
            "preds = best_pipeline.predict(X_test)\n\n"
            "plt.figure(figsize=(8, 6))\n"
            "plt.scatter(y_test, preds, alpha=0.5, color='blue')\n"
            "plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')\n"
            "plt.xlabel('Actual Values')\n"
            "plt.ylabel('Predicted Values')\n"
            "plt.title(f'{best_model_name}: Actual vs Predicted')\n"
            "plt.show()"
        ),
    },
]


if __name__ == '__main__':
    create_notebook('level_2_intermediate/01_regression_modeling.ipynb', nb2_1)
    print("Regression notebook fixed without preprocessing leakage.")
