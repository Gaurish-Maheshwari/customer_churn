import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import joblib

def train_and_save_model():
    print("Loading data...")
    df = pd.read_csv('cleaned_churn_data.csv')

    X = df.drop(columns=['churn'])
    y = df['churn']

    # Define categorical and numerical columns
    categorical_cols = ['country', 'gender']
    numerical_cols = ['credit_score', 'age', 'tenure', 'balance', 'products_number', 'credit_card', 'active_member', 'estimated_salary']

    # Create preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(drop='first'), categorical_cols)
        ])

    # Append Logistic Regression to the pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, random_state=42))
    ])

    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("Training Logistic Regression model...")
    pipeline.fit(X_train, y_train)

    score = pipeline.score(X_test, y_test)
    print(f"Model Accuracy: {score * 100:.2f}%")

    # Save the model
    joblib.dump(pipeline, 'churn_model.pkl')
    print("Model saved to churn_model.pkl")

if __name__ == "__main__":
    train_and_save_model()