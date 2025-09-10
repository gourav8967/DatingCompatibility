import pandas as pd
import numpy as np

def generate_dating_data(num_samples=1000):
    """Generates a synthetic dataset for a dating matcher project."""

    ages_user1 = np.random.randint(18, 60, num_samples)
    ages_user2 = np.random.randint(18, 60, num_samples)

    age_difference = np.abs(ages_user1 - ages_user2)
    shared_interests = np.random.randint(0, 10, num_samples)
    proximity = np.random.uniform(0, 50, num_samples)
    profile_completeness_user1 = np.random.uniform(0.5, 1.0, num_samples)
    profile_completeness_user2 = np.random.uniform(0.5, 1.0, num_samples)

    match_score = (10 - age_difference / 4.0) + (shared_interests * 0.8) + (50 - proximity) / 10.0
    match_score = np.clip(match_score, 0, 10)

    data = pd.DataFrame({
        'age_difference': age_difference,
        'shared_interests': shared_interests,
        'proximity': proximity,
        'profile_completeness_user1': profile_completeness_user1,
        'profile_completeness_user2': profile_completeness_user2,
        'match_score': match_score
    })

    data.to_csv('data/dating_data.csv', index=False)
    print("Synthetic dataset created and saved to 'data/dating_data.csv'")

if __name__ == "__main__":
    generate_dating_data()