import json
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
import great_expectations as ge
from src.config import DATA_RAW_PATH, DATA_PROCESSED_TRAIN, DATA_PROCESSED_TEST, BASE_DIR

def validate_data(df: pd.DataFrame, results_path: Path) -> bool:
    """Validates the input dataframe using Great Expectations."""
    print("Running Great Expectations data validation...")
    
    # Convert to GE dataset
    ge_df = ge.from_pandas(df)
    
    # Define expectations
    ge_df.expect_column_to_exist("churn")
    ge_df.expect_column_values_to_be_in_set("churn", [0, 1])
    ge_df.expect_column_values_to_be_between("age", 18, 100)
    ge_df.expect_column_values_to_be_between("tenure", 0, 20)
    ge_df.expect_column_values_to_be_between("balance", 0, 300000)
    ge_df.expect_column_to_exist("credit_score")
    ge_df.expect_column_to_exist("estimated_salary")
    
    # Run validation
    validation_results = ge_df.validate()
    
    # Format and save output
    results_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to standard dict to serialize to JSON safely
    if hasattr(validation_results, "to_json_dict"):
        results_dict = validation_results.to_json_dict()
    else:
        results_dict = dict(validation_results)
        
    # Ensure success is at the root and serialized as bool
    if "success" not in results_dict:
        results_dict["success"] = bool(validation_results.get("success", False))
        
    with open(results_path, "w") as f:
        json.dump(results_dict, f, indent=2)
        
    success = results_dict.get("success", False)
    print(f"Validation finished. Success: {success}. Results saved to: {results_path}")
    return success

def process_data(raw_path: Path, train_out_path: Path, test_out_path: Path) -> None:
    """Loads raw data, validates it, preprocesses it, and splits into train/test sets."""
    print(f"Reading raw data from {raw_path}...")
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data file not found at {raw_path}. Run generate_data.py first.")
        
    df = pd.read_csv(raw_path)
    
    # Run validation
    validation_results_path = BASE_DIR / "great_expectations" / "uncommitted" / "validations" / "churn_suite" / "results.json"
    validation_success = validate_data(df, validation_results_path)
    
    if not validation_success:
        print("WARNING: Data validation failed! Proceeding with processing anyway.")
    
    # Perform basic cleaning/processing (e.g. drop duplicates, handle missing if any)
    df = df.drop_duplicates()
    
    # Split into train/test
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['churn'])
    
    # Save processed files
    train_out_path.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(train_out_path, index=False)
    test_df.to_csv(test_out_path, index=False)
    
    print(f"Processed train data saved to: {train_out_path}")
    print(f"Processed test data saved to: {test_out_path}")

if __name__ == "__main__":
    process_data(DATA_RAW_PATH, DATA_PROCESSED_TRAIN, DATA_PROCESSED_TEST)
