import streamlit as st
import pandas as pd
import joblib

@st.cache_resource
def load_models():
    """Loads all the pre-trained models."""
    models = {}
    models['linear_regression'] = joblib.load('models/linear_regression_model.pkl')
    models['lasso_regression'] = joblib.load('models/lasso_regression_model.pkl')
    models['random_forest'] = joblib.load('models/random_forest_model.pkl')
    models['knn'] = joblib.load('models/knn_classifier_model.pkl')
    return models

models = load_models()

st.title('Heart Compatibility ❤️')
st.markdown("""
This application predicts a match score and quality for two users
based on their profile data using four different machine learning models.
""")

st.header('Enter User Profile Data')

with st.container():
    st.subheader('User 1')
    age1 = st.slider('Age of User 1', 18, 60, 25)
    completeness1 = st.slider('Profile Completeness (User 1)', 0.0, 1.0, 0.85)
    interests1 = st.multiselect(
        'Interests of User 1',
        ['Movies', 'Reading', 'Hiking', 'Music', 'Gaming', 'Cooking', 'Traveling'],
        ['Reading', 'Movies']
    )

with st.container():
    st.subheader('User 2')
    age2 = st.slider('Age of User 2', 18, 60, 28)
    completeness2 = st.slider('Profile Completeness (User 2)', 0.0, 1.0, 0.9)
    interests2 = st.multiselect(
        'Interests of User 2',
        ['Movies', 'Reading', 'Hiking', 'Music', 'Gaming', 'Cooking', 'Traveling'],
        ['Music', 'Hiking']
    )

shared_interests = len(set(interests1).intersection(set(interests2)))
proximity = st.slider('Proximity (distance in km)', 0.0, 50.0, 10.0)

match_features = pd.DataFrame({
    'age_difference': [abs(age1 - age2)],
    'shared_interests': [shared_interests],
    'proximity': [proximity],
    'profile_completeness_user1': [completeness1],
    'profile_completeness_user2': [completeness2]
})

if st.button('Predict Match Score'):
    st.markdown("---")
    st.header("Prediction Results")
    
    lr_pred = models['linear_regression'].predict(match_features)[0]
    lasso_pred = models['lasso_regression'].predict(match_features)[0]
    rf_pred = models['random_forest'].predict(match_features)[0]
    
    knn_pred = models['knn'].predict(match_features)[0]

    st.subheader("Regression Models (Predicting Score 0-10)")
    st.info(f"Linear Regression: **{lr_pred:.2f}**")
    st.info(f"Lasso Regression: **{lasso_pred:.2f}**")
    st.success(f"Random Forest: **{rf_pred:.2f}**")
    
    st.subheader("KNN Model (Predicting Quality)")
    st.success(f"KNN Classifier: **{knn_pred}**")

