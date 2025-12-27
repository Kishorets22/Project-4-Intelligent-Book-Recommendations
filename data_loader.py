"""
Data loading and merging utilities
"""

import pandas as pd
import os
from pathlib import Path


def load_raw_data(catalog_path, advanced_features_path):
    """
    Load raw datasets from CSV files
    
    Parameters:
    -----------
    catalog_path : str
        Path to the basic catalog CSV file
    advanced_features_path : str
        Path to the advanced features CSV file
    
    Returns:
    --------
    tuple : (catalog_df, advanced_df)
        Two dataframes containing the loaded data
    """
    catalog_df = pd.read_csv(catalog_path)
    advanced_df = pd.read_csv(advanced_features_path)
    
    return catalog_df, advanced_df


def merge_datasets(catalog_df, advanced_df, on=['Book Name', 'Author'], how='outer'):
    """
    Merge two datasets based on common attributes
    
    Parameters:
    -----------
    catalog_df : pd.DataFrame
        Basic catalog dataframe
    advanced_df : pd.DataFrame
        Advanced features dataframe
    on : list
        Columns to merge on
    how : str
        Type of merge (inner, outer, left, right)
    
    Returns:
    --------
    pd.DataFrame
        Merged dataframe
    """
    merged_df = pd.merge(
        catalog_df,
        advanced_df,
        on=on,
        how=how,
        suffixes=('_basic', '_advanced')
    )
    
    return merged_df


if __name__ == "__main__":
    # Example usage
    base_path = Path(__file__).parent.parent.parent
    catalog_path = base_path / "data" / "raw" / "Audible_Catlog.csv"
    advanced_path = base_path / "data" / "raw" / "Audible_Catlog_Advanced_Features.csv"
    
    if catalog_path.exists() and advanced_path.exists():
        catalog, advanced = load_raw_data(catalog_path, advanced_path)
        print(f"Catalog shape: {catalog.shape}")
        print(f"Advanced features shape: {advanced.shape}")
        
        merged = merge_datasets(catalog, advanced)
        print(f"Merged shape: {merged.shape}")


