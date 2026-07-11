import numpy as np
import pandas as pd
from src.config import DATA_RAW_DIR

def generate_churn_data(seed=42, drift=False):
    np.random.seed(seed)
    n_samples = 1000
    
    credit_score = np.random.normal(650, 100, n_samples).clip(300, 850)
    
    if drift:
        # Shift age distribution and balance to simulate drift
        age = np.random.normal(52, 10, n_samples).clip(18, 90)
        balance = np.random.normal(120000, 40000, n_samples).clip(0, 250000)
        is_active_member = np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3]) # less active
    else:
        age = np.random.normal(38, 12, n_samples).clip(18, 90)
        balance = np.random.normal(70000, 50000, n_samples).clip(0, 250000)
        is_active_member = np.random.choice([0, 1], size=n_samples, p=[0.5, 0.5])
        
    tenure = np.random.randint(0, 11, n_samples)
    num_of_products = np.random.choice([1, 2, 3, 4], size=n_samples, p=[0.5, 0.4, 0.08, 0.02])
    has_cr_card = np.random.choice([0, 1], size=n_samples, p=[0.3, 0.7])
    estimated_salary = np.random.uniform(10000, 200000, n_samples)
    
    # Logit churn formula with some random variation
    z = (0.05 * (age - 38) + 
         0.00001 * (balance - 70000) - 
         0.8 * is_active_member - 
         0.002 * (credit_score - 650) - 
         0.05 * tenure - 1.0)
    
    prob = 1 / (1 + np.exp(-z))
    churn = (np.random.rand(n_samples) < prob).astype(int)
    
    df = pd.DataFrame({
        'credit_score': credit_score,
        'age': age,
        'tenure': tenure,
        'balance': balance,
        'num_of_products': num_of_products,
        'has_cr_card': has_cr_card,
        'is_active_member': is_active_member,
        'estimated_salary': estimated_salary,
        'churn': churn
    })
    return df

def main():
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save baseline training dataset
    train_df = generate_churn_data(seed=42, drift=False)
    train_path = DATA_RAW_DIR / "customer_churn.csv"
    train_df.to_csv(train_path, index=False)
    print(f"Generated baseline raw dataset at: {train_path}")
    
    # Save drift/production simulation dataset
    prod_df = generate_churn_data(seed=43, drift=True)
    prod_path = DATA_RAW_DIR / "production_churn.csv"
    prod_df.to_csv(prod_path, index=False)
    print(f"Generated drifted production dataset at: {prod_path}")

if __name__ == "__main__":
    main()
