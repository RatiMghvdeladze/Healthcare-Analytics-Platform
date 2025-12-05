import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


class HealthcareAnalyzer:
    def __init__(self, data_path):
        self.data = pd.read_csv(data_path)
        self.X = None
        self.y = None
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.model = None

    def preprocess_data(self):
        # here i create a proper copy of the selected features below
        pd.set_option('future.no_silent_downcasting', True)
        selected_columns = ['Age', 'Gender', 'Blood Type', 'Medical Condition',
                            'Billing Amount', 'Room Number', 'Admission Type', 'Medication']
        self.X = self.data[selected_columns].copy()

        categorical_columns = ['Gender', 'Blood Type', 'Admission Type', 'Medication']
        for col in categorical_columns:
            self.X.loc[:, col] = self.label_encoder.fit_transform(self.X[col].values)

        condition_counts = self.X['Medical Condition'].value_counts()
        print("\nMedical Condition Distribution:")
        print(condition_counts)

        # replacing the unknown values and creating target variables
        self.X.loc[:, 'Medical Condition'] = self.X['Medical Condition'].replace("unknown", "Non-Cancer")
        self.y = self.label_encoder.fit_transform(self.X['Medical Condition'].values)

        self.X = self.X.drop('Medical Condition', axis=1)

        self.X.loc[:, 'Billing Amount'] = pd.to_numeric(self.X['Billing Amount'], errors='coerce')
        mean_billing = self.X['Billing Amount'].mean()
        self.X.loc[:, 'Billing Amount'] = (self.X['Billing Amount']
                                           .fillna(mean_billing)
                                           .infer_objects(copy=False))

        self.create_exploratory_visualizations()

        return self.X, self.y

    def calculate_feature_correlations(self):
        # just calculatingg correlations between features and target
        correlations = []
        for col in self.X.columns:
            x = self.X[col].values.astype(float)
            y = self.y.astype(float)

            try:
                correlation = abs(np.corrcoef(x, y)[0, 1])
                if np.isnan(correlation):
                    correlation = 0
            except:
                correlation = 0

            correlations.append(correlation)

        return correlations

    def visualize_model_performance(self, y_test, y_pred):
        # just a confusion matrix
        plt.figure(figsize=(10, 8))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.label_encoder.classes_,
                    yticklabels=self.label_encoder.classes_)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45)
        plt.yticks(rotation=45)
        plt.tight_layout()
        plt.show()
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred,
                                    target_names=self.label_encoder.classes_))
        correlations = self.calculate_feature_correlations()
        feature_corr = pd.DataFrame({
            'feature': self.X.columns,
            'correlation': correlations
        }).sort_values('correlation', ascending=False)

        plt.figure(figsize=(10, 5))
        sns.barplot(data=feature_corr, x='correlation', y='feature')
        plt.title('Feature Importance (Correlation with Target)')
        plt.show()

    def create_exploratory_visualizations(self):
        fig = plt.figure(figsize=(15, 10))

        #age distribution
        plt.subplot(2, 2, 1)
        sns.histplot(data=self.data, x='Age', bins=30)
        plt.title('Age Distribution')

        #billing amount distribution
        plt.subplot(2, 2, 2)
        sns.boxplot(data=self.data, y='Billing Amount')
        plt.title('Billing Amount Distribution')

        # medical condition count
        plt.subplot(2, 2, 3)
        condition_counts = self.data['Medical Condition'].value_counts()
        sns.barplot(x=condition_counts.values[:5], y=condition_counts.index[:5])
        plt.title('Top 5 Medical Conditions')
        plt.xlabel('Count')

        plt.subplot(2, 2, 4)
        sns.scatterplot(data=self.data, x='Age', y='Billing Amount', alpha=0.5)
        plt.title('Age vs Billing Amount')

        plt.tight_layout()
        plt.show()

    def find_optimal_k(self, max_k=20):
        X_train, X_test, y_train, y_test = train_test_split(self.X, self.y, test_size=0.3, random_state=42)
        X_train_scaled = self.scaler.fit_transform(X_train)

        k_range = range(1, max_k + 1, 2)
        k_scores = []

        for k in k_range:
            knn = KNeighborsClassifier(n_neighbors=k)
            score = cross_val_score(knn, X_train_scaled, y_train, cv=3).mean()
            k_scores.append(score)
            print(f"Testing k={k}, Score: {score:.4f}")

        plt.figure(figsize=(8, 5))
        plt.plot(k_range, k_scores, 'bo-')
        plt.xlabel('Value of K')
        plt.ylabel('Cross-validated Accuracy')
        plt.title('Accuracy vs K Value')
        plt.show()

        optimal_k = k_range[np.argmax(k_scores)]
        print(f"\nOptimal k value: {optimal_k}")
        return optimal_k

    def train_model(self, k=5):
        # now im training model and visualizing it
        X_train, X_test, y_train, y_test = train_test_split(self.X, self.y, test_size=0.3, random_state=42)

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.model = KNeighborsClassifier(n_neighbors=k)
        self.model.fit(X_train_scaled, y_train)

        y_pred = self.model.predict(X_test_scaled)

        self.visualize_model_performance(y_test, y_pred)

        return self.model

    def predict_new_case(self, new_data):
        # predict and visualize the predicted probabilities
        if self.model is None:
            raise ValueError("upss sorry user , model hasnt been trained yet")

        new_data_processed = new_data.copy()
        categorical_columns = ['Gender', 'Blood Type', 'Admission Type', 'Medication']
        for col in categorical_columns:
            new_data_processed[col] = self.label_encoder.fit_transform(new_data_processed[col])

        new_data_scaled = self.scaler.transform(new_data_processed)

        prediction = self.model.predict(new_data_scaled)
        probabilities = self.model.predict_proba(new_data_scaled)[0]

        plt.figure(figsize=(10, 5))
        sns.barplot(x=self.label_encoder.classes_, y=probabilities)
        plt.title('Prediction Probabilities')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

        return self.label_encoder.inverse_transform(prediction), probabilities


def run_analysis(data_path):
    analyzer = HealthcareAnalyzer(data_path)

    print("preprocessing data...")
    X, y = analyzer.preprocess_data()

    print("\nfinding optimal k...")
    optimal_k = analyzer.find_optimal_k(max_k=15)

    print("\ntraining model...")
    model = analyzer.train_model(k=optimal_k)

    return analyzer


if __name__ == "__main__":
    analyzer = run_analysis('../data/SmallerDataSet.csv')