"""
Data cleaning and preprocessing utilities
"""

import pandas as pd
import numpy as np
import re


def handle_missing_values(df, strategy='drop'):
    """
    Handle missing values in the dataframe
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    strategy : str
        Strategy to handle missing values ('drop', 'mean', 'median', 'mode', 'forward_fill')
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with handled missing values
    """
    df_cleaned = df.copy()
    
    if strategy == 'drop':
        df_cleaned = df_cleaned.dropna()
    elif strategy == 'mean':
        numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns
        df_cleaned[numeric_cols] = df_cleaned[numeric_cols].fillna(df_cleaned[numeric_cols].mean())
    elif strategy == 'median':
        numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns
        df_cleaned[numeric_cols] = df_cleaned[numeric_cols].fillna(df_cleaned[numeric_cols].median())
    elif strategy == 'mode':
        for col in df_cleaned.columns:
            mode_value = df_cleaned[col].mode()[0] if not df_cleaned[col].mode().empty else None
            if mode_value is not None:
                df_cleaned[col] = df_cleaned[col].fillna(mode_value)
    elif strategy == 'forward_fill':
        df_cleaned = df_cleaned.fillna(method='ffill')
    
    return df_cleaned


def remove_duplicates(df, subset=None):
    """
    Remove duplicate records
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    subset : list, optional
        Columns to consider when identifying duplicates
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with duplicates removed
    """
    return df.drop_duplicates(subset=subset, keep='first')


def standardize_ratings(df, rating_col='Rating'):
    """
    Standardize rating values to a common scale (0-5)
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    rating_col : str
        Name of the rating column
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with standardized ratings
    """
    df_std = df.copy()
    
    if rating_col in df_std.columns:
        # Ensure ratings are between 0 and 5
        df_std[rating_col] = df_std[rating_col].clip(0, 5)
    
    return df_std


def clean_text_column(df, col_name):
    """
    Clean text columns by removing special characters and extra whitespace
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    col_name : str
        Name of the text column to clean
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with cleaned text column
    """
    df_cleaned = df.copy()
    
    if col_name in df_cleaned.columns:
        df_cleaned[col_name] = df_cleaned[col_name].astype(str)
        df_cleaned[col_name] = df_cleaned[col_name].apply(
            lambda x: re.sub(r'\s+', ' ', x.strip()) if pd.notna(x) else x
        )
    
    return df_cleaned


def extract_genres(df, genre_col='Ranks and Genre'):
    """
    Extract genres from the 'Ranks and Genre' column
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    genre_col : str
        Name of the genre column
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with extracted genres
    """
    df_extracted = df.copy()
    
    if genre_col in df_extracted.columns:
        # Extract genres (this is a placeholder - adjust based on actual format)
        df_extracted['Genres'] = df_extracted[genre_col].apply(
            lambda x: str(x).split(',') if pd.notna(x) else []
        )
    
    return df_extracted


