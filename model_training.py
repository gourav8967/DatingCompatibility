import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, classification_report
import joblib

def train_and_evaluate_models():
    """Trains and evaluates Linear Regression, Lasso, Random Forest, and KNN models."""

    try:
        data = pd.read_csv('data/dating_data.csv')
    except FileNotFoundError:
        print("Dataset not found. Please run data_generator.py first.")
        return

    features = ['age_difference', 'shared_interests', 'proximity', 'profile_completeness_user1', 'profile_completeness_user2']
    target_regression = 'match_score'

    X = data[features]
    y_reg = data[target_regression]

    X_train, X_test, y_reg_train, y_reg_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)


    print("--- Training Regression Models ---")

 
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_reg_train)
    lr_pred = lr_model.predict(X_test)
    print("\nLinear Regression Performance:")
    print(f"MAE: {mean_absolute_error(y_reg_test, lr_pred):.2f}")
    print(f"R-squared: {r2_score(y_reg_test, lr_pred):.2f}")
    joblib.dump(lr_model, 'models/linear_regression_model.pkl')

 
    lasso_model = Lasso(alpha=0.1)
    lasso_model.fit(X_train, y_reg_train)
    lasso_pred = lasso_model.predict(X_test)
    print("\nLasso Regression Performance:")
    print(f"MAE: {mean_absolute_error(y_reg_test, lasso_pred):.2f}")
    print(f"R-squared: {r2_score(y_reg_test, lasso_pred):.2f}")
    joblib.dump(lasso_model, 'models/lasso_regression_model.pkl')


    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_reg_train)
    rf_pred = rf_model.predict(X_test)
    print("\nRandom Forest Regression Performance:")
    print(f"MAE: {mean_absolute_error(y_reg_test, rf_pred):.2f}")
    print(f"R-squared: {r2_score(y_reg_test, rf_pred):.2f}")
    joblib.dump(rf_model, 'models/random_forest_model.pkl')


    print("\n--- Training KNN Classification Model ---")

    data['match_quality'] = pd.cut(data['match_score'], bins=[0, 4, 7, 10], labels=['Poor', 'Average', 'Good'])
    y_class = data['match_quality']

    X_train_class, X_test_class, y_class_train, y_class_test = train_test_split(X, y_class, test_size=0.2, random_state=42)

    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_train_class, y_class_train)
    knn_pred = knn_model.predict(X_test_class)
    print("\nKNN Classifier Performance:")
    print(f"Accuracy: {accuracy_score(y_class_test, knn_pred):.2f}")
    print("\nClassification Report:")
    print(classification_report(y_class_test, knn_pred))
    joblib.dump(knn_model, 'models/knn_classifier_model.pkl')

    print("\nAll models trained and saved successfully.")

if __name__ == "__main__":
    train_and_evaluate_models()