import pandas as pd
from src.data_preprocessing import load_data

def test_load_data():
    df = load_data('data/train.csv')
    assert isinstance(df, pd.DataFrame), "The output should be a pandas DataFrame"
    assert not df.empty, "The DataFrame should not be empty"
    assert 'target' in df.columns, "The DataFrame should contain a 'target' column"

def test_data_shape():
    df = load_data('data/train.csv')
    assert df.shape[1] == 5, "The DataFrame should have 5 columns (4 features + target)"  # Adjust based on actual dataset structure

def test_data_types():
    df = load_data('data/train.csv')
    assert df.dtypes['target'] == 'int64', "The target column should be of type int64"
    assert df.dtypes['feature1'] == 'float64', "Feature1 should be of type float64"  # Adjust based on actual feature names and types
    # Add more assertions for other features as necessary