"""
Data generation script for the Symptom Checker AI project.
Generates a synthetic dataset with realistic symptom-condition relationships.

Usage: python -m src.generate_data
"""

import numpy as np
import pandas as pd

from src.config import (
    RAW_DATASET_PATH,
    SYMPTOMS,
    CONDITIONS,
    RANDOM_STATE,
    ensure_directories,
)


# Symptom probability table for each condition
# Each value represents the probability of a symptom being present (1) for that condition
# These probabilities are based on general medical knowledge for demonstration purposes
SYMPTOM_PROBABILITIES = {
    "Common Cold": {
        "fever": 0.20,
        "cough": 0.70,
        "sore_throat": 0.60,
        "runny_nose": 0.80,
        "sneezing": 0.50,
        "headache": 0.30,
        "body_ache": 0.20,
        "fatigue": 0.40,
        "chills": 0.15,
        "shortness_of_breath": 0.05,
        "loss_of_smell": 0.10,
        "loss_of_taste": 0.10,
        "nausea": 0.10,
        "itchy_eyes": 0.15,
        "chest_pain": 0.02,
        "diarrhea": 0.05,
    },
    "Flu": {
        "fever": 0.85,
        "cough": 0.80,
        "sore_throat": 0.40,
        "runny_nose": 0.40,
        "sneezing": 0.20,
        "headache": 0.70,
        "body_ache": 0.75,
        "fatigue": 0.85,
        "chills": 0.70,
        "shortness_of_breath": 0.15,
        "loss_of_smell": 0.05,
        "loss_of_taste": 0.05,
        "nausea": 0.25,
        "itchy_eyes": 0.05,
        "chest_pain": 0.05,
        "diarrhea": 0.15,
    },
    "Allergy": {
        "fever": 0.02,
        "cough": 0.30,
        "sore_throat": 0.20,
        "runny_nose": 0.85,
        "sneezing": 0.90,
        "headache": 0.15,
        "body_ache": 0.05,
        "fatigue": 0.20,
        "chills": 0.02,
        "shortness_of_breath": 0.10,
        "loss_of_smell": 0.05,
        "loss_of_taste": 0.02,
        "nausea": 0.02,
        "itchy_eyes": 0.85,
        "chest_pain": 0.02,
        "diarrhea": 0.01,
    },
    "COVID-like Illness": {
        "fever": 0.70,
        "cough": 0.75,
        "sore_throat": 0.40,
        "runny_nose": 0.30,
        "sneezing": 0.15,
        "headache": 0.55,
        "body_ache": 0.50,
        "fatigue": 0.75,
        "chills": 0.50,
        "shortness_of_breath": 0.45,
        "loss_of_smell": 0.55,
        "loss_of_taste": 0.50,
        "nausea": 0.25,
        "itchy_eyes": 0.10,
        "chest_pain": 0.20,
        "diarrhea": 0.25,
    },
    "Healthy": {
        "fever": 0.01,
        "cough": 0.02,
        "sore_throat": 0.02,
        "runny_nose": 0.03,
        "sneezing": 0.03,
        "headache": 0.05,
        "body_ache": 0.03,
        "fatigue": 0.05,
        "chills": 0.01,
        "shortness_of_breath": 0.01,
        "loss_of_smell": 0.005,
        "loss_of_taste": 0.005,
        "nausea": 0.02,
        "itchy_eyes": 0.02,
        "chest_pain": 0.01,
        "diarrhea": 0.02,
    },
}


def generate_synthetic_data(
    n_samples: int = 3000,
    noise_rate: float = 0.08,
    label_noise_rate: float = 0.03,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Generate a synthetic dataset for symptom-based disease prediction.

    Args:
        n_samples: Number of samples to generate (default: 3000)
        noise_rate: Rate of random noise to add to symptoms (default: 0.08, 8%)
        label_noise_rate: Rate of label noise to create class overlap (default: 0.03, 3%)
        random_state: Random seed for reproducibility

    Returns:
        DataFrame with symptoms as binary columns and 'condition' as target

    The generation process:
    1. Assign each sample to a condition based on specified class balance
    2. Generate symptoms based on condition-specific probability tables
    3. Add random noise to symptoms (flip some 0s to 1s and vice versa)
    4. Add label noise to create realistic class overlap
    """
    np.random.seed(random_state)

    # Class distribution (mildly imbalanced)
    # Cold 25%, Flu 20%, Allergy 20%, COVID-like 15%, Healthy 20%
    class_weights = [0.25, 0.20, 0.20, 0.15, 0.20]
    n_per_class = [int(n_samples * w) for w in class_weights]
    # Adjust to ensure we get exactly n_samples
    n_per_class[0] += n_samples - sum(n_per_class)

    all_data = []

    for condition, n in zip(CONDITIONS, n_per_class):
        # Get symptom probabilities for this condition
        probs = SYMPTOM_PROBABILITIES[condition]

        # Generate symptoms based on probabilities
        data = {}
        for symptom in SYMPTOMS:
            # Each symptom is generated independently based on its probability
            data[symptom] = np.random.binomial(n=1, p=probs[symptom], size=n)

        df = pd.DataFrame(data)
        df["condition"] = condition
        all_data.append(df)

    # Combine all conditions
    dataset = pd.concat(all_data, ignore_index=True)

    # Shuffle the dataset
    dataset = dataset.sample(frac=1, random_state=random_state).reset_index(drop=True)

    # Add random noise to symptoms (5-10% of values)
    # This makes the data more realistic by introducing variation
    for symptom in SYMPTOMS:
        noise_mask = np.random.random(n_samples) < noise_rate
        dataset.loc[noise_mask, symptom] = 1 - dataset.loc[noise_mask, symptom]

    # Add label noise (3% of labels are randomly changed)
    # This creates class overlap, making the classification task more realistic
    n_label_noise = int(n_samples * label_noise_rate)
    noise_indices = np.random.choice(n_samples, n_label_noise, replace=False)
    for idx in noise_indices:
        current_condition = dataset.loc[idx, "condition"]
        other_conditions = [c for c in CONDITIONS if c != current_condition]
        dataset.loc[idx, "condition"] = np.random.choice(other_conditions)

    return dataset


def main():
    """Main function to generate and save the synthetic dataset."""
    print("=" * 60)
    print("Step 1: Data Generation")
    print("=" * 60)

    # Ensure directories exist
    ensure_directories()

    print("\nGenerating synthetic dataset...")
    print(f"  - Number of samples: 3000")
    print(f"  - Number of symptoms: {len(SYMPTOMS)}")
    print(f"  - Target conditions: {len(CONDITIONS)}")
    print(f"  - Random state: {RANDOM_STATE}")

    # Generate the dataset
    df = generate_synthetic_data()

    # Save to CSV
    df.to_csv(RAW_DATASET_PATH, index=False)
    print(f"\nDataset saved to: {RAW_DATASET_PATH}")

    # Print dataset info
    print("\n" + "-" * 40)
    print("Dataset Shape:")
    print(f"  {df.shape[0]} rows x {df.shape[1]} columns")

    print("\n" + "-" * 40)
    print("Data Types:")
    print(df.dtypes.to_string())

    print("\n" + "-" * 40)
    print("First 10 rows:")
    print(df.head(10).to_string())

    print("\n" + "-" * 40)
    print("Class Distribution:")
    class_counts = df["condition"].value_counts()
    for condition, count in class_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {condition}: {count} ({percentage:.1f}%)")

    print("\n" + "=" * 60)
    print("Data generation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
