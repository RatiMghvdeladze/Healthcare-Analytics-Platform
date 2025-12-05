# Healthcare Analytics Platform

## Project File Structure


## Explanation of Structure

### 1. `data/`
- **raw/**: Store the raw dataset files here.
  - **health_data.csv**: The raw healthcare dataset.
- **processed/**: Store the processed dataset files here.
  - **cleaned_data.csv**: The cleaned and preprocessed dataset ready for analysis.

### 2. `notebooks/`
- **EDA.ipynb**: Jupyter notebook for Exploratory Data Analysis (EDA).
  - Code for data visualization, summary statistics, and insights.
- **model_training.ipynb**: Jupyter notebook for training machine learning models.
  - Code for splitting data, training models, and evaluating their performance.

### 3. `src/`

#### **data_processing.py**
Contains functions for data loading, cleaning, and preprocessing.

```python
import pandas as pd

def load_data(file_path):
    """Load dataset from a CSV file."""
    return pd.read_csv(file_path)

def clean_data(df):
    """Clean and preprocess the dataset."""
    df.fillna(method='ffill', inplace=True)  # Handle missing values
    df = df[(df['age'] > 0) & (df['age'] < 100)]  # Remove outliers
    return df

def save_data(df, file_path):
    """Save the cleaned dataset to a CSV file."""
    df.to_csv(file_path, index=False)

```
## eda.py

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def summary_statistics(df):
    """Print summary statistics of the dataframe."""
    print(df.describe())

def plot_histogram(df, column):
    """Plot histogram for a specific column."""
    sns.histplot(df[column], kde=True)
    plt.show()

def plot_boxplot(df, column_x, column_y):
    """Plot boxplot to compare groups."""
    sns.boxplot(x=column_x, y=column_y, data=df)
    plt.show()

```

### ml_models.py

```python
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def train_test_split_data(df, features, target, test_size=0.3, random_state=42):
    """Split the data into training and testing sets."""
    X = df[features]
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def train_random_forest(X_train, y_train):
    """Train a Random Forest model."""
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    return model

def train_logistic_regression(X_train, y_train):
    """Train a Logistic Regression model."""
    model = LogisticRegression()
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluate the model's performance."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model accuracy: {accuracy}")
    return accuracy

```

### utils.py

```python
import os

def create_directory(path):
    """Create a directory if it does not exist."""
    if not os.path.exists(path):
        os.makedirs(path)

```

### Tests

```python
import unittest
from src.data_processing import load_data, clean_data

class TestDataProcessing(unittest.TestCase):
    def test_load_data(self):
        df = load_data('data/raw/health_data.csv')
        self.assertFalse(df.empty)

    def test_clean_data(self):
        df = load_data('data/raw/health_data.csv')
        cleaned_df = clean_data(df)
        self.assertFalse(cleaned_df.isnull().values.any())

if __name__ == '__main__':
    unittest.main()

```

#### it should look like that:

```txt
HealthcareAnalyticsPlatform/
├── data/
│   └── health_data.csv
│   └── cleaned_data.csv
├── notebooks/
│   ├── EDA.ipynb
│   └── model_training.ipynb
├── src/
│   ├── __init__.py
│   ├── data_processing.py
│   ├── eda.py
│   ├── ml_models.py
│   ├── utils.py
├── tests/
│   ├── __init__.py
│   ├── test_data_processing.py
├── .gitignore
├── README.md
├── requirements.txt
├── presentation/
│   ├── slides.pptx
│   └── demo_script.md
└── main.py
```