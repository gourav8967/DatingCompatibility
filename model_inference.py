import pandas as pd
import joblib

def make_prediction(model_path, new_data):
    """
    Loads a model and makes a prediction on new data.
    """
    try:
        model = joblib.load(model_path)
        data_df = pd.DataFrame([new_data])
        prediction = model.predict(data_df)
        return prediction[0]
    except FileNotFoundError:
        return "Model file not found. Please run model_training.py first."

if __name__ == "__main__":
    user_profile_1 = {
        'age': 25,
        'profile_completeness': 0.9,
        'interests': ['hiking', 'movies', 'reading']
    }

    user_profile_2 = {
        'age': 28,
        'profile_completeness': 0.85,
        'interests': ['hiking', 'painting', 'reading', 'music']
    }

    shared_interests_count = len(set(user_profile_1['interests']).intersection(set(user_profile_2['interests'])))

    new_match_features = {
        'age_difference': abs(user_profile_1['age'] - user_profile_2['age']),
        'shared_interests': shared_interests_count,
        'proximity': 5.0,
        'profile_completeness_user1': user_profile_1['profile_completeness'],
        'profile_completeness_user2': user_profile_2['profile_completeness']
    }

    rf_prediction = make_prediction('models/random_forest_model.pkl', new_match_features)
    print(f"Predicted Match Score (Random Forest): {rf_prediction:.2f}")

    knn_prediction = make_prediction('models/knn_classifier_model.pkl', new_match_features)
    print(f"Predicted Match Quality (KNN): {knn_prediction}")