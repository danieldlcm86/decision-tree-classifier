def load_data(file_path):
    import pandas as pd
    
    # Load the dataset from the specified CSV file
    data = pd.read_csv(file_path)
    
    # Assuming the target column is named 'target'
    if 'target' not in data.columns:
        raise ValueError("The dataset must contain a 'target' column.")
    
    return data

def preprocess_data(data):
    # Perform any necessary preprocessing steps here
    # For example, handling missing values, encoding categorical variables, etc.
    
    # This is a placeholder for actual preprocessing logic
    return data.dropna()  # Example: dropping rows with missing values