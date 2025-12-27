"""
Easy Level Questions Page
Answers basic analytical questions about the dataset
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / 'src'))

# Page config
st.set_page_config(
    page_title="Easy Level Questions",
    page_icon="📊",
    layout="wide"
)

@st.cache_data
def load_data():
    """Load and cache the data"""
    try:
        # Try to load processed data first
        processed_path = Path(__file__).parent.parent.parent / 'data' / 'processed' / 'cleaned_books.csv'
        if processed_path.exists():
            return pd.read_csv(processed_path)
        
        # Otherwise load and merge raw data
        raw_path = Path(__file__).parent.parent.parent / 'data' / 'raw'
        catalog_df = pd.read_csv(raw_path / 'Audible_Catlog.csv')
        advanced_df = pd.read_csv(raw_path / 'Audible_Catlog_Advanced_Features.csv')
        
        # Merge datasets
        merged_df = pd.merge(
            catalog_df,
            advanced_df,
            on=['Book Name', 'Author'],
            how='outer',
            suffixes=('_basic', '_advanced')
        )
        
        # Clean rating columns
        if 'Rating_basic' in merged_df.columns and 'Rating_advanced' in merged_df.columns:
            merged_df['Rating'] = merged_df['Rating_advanced'].fillna(merged_df['Rating_basic'])
        elif 'Rating_advanced' in merged_df.columns:
            merged_df['Rating'] = merged_df['Rating_advanced']
        else:
            merged_df['Rating'] = merged_df.get('Rating_basic', merged_df.get('Rating', 0))
        
        # Handle "Number of Reviews" column variations
        review_cols = [col for col in merged_df.columns if 'review' in col.lower() and 'number' in col.lower()]
        if review_cols:
            # Use the first matching column
            if 'Number of Reviews' not in merged_df.columns:
                merged_df['Number of Reviews'] = merged_df[review_cols[0]]
        
        return merged_df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

def extract_genres(df):
    """Extract genres from Ranks and Genre column"""
    if 'Ranks and Genre' not in df.columns:
        return df
    
    df = df.copy()
    df['Genres'] = df['Ranks and Genre'].apply(
        lambda x: str(x).split(',') if pd.notna(x) else []
    )
    
    # Extract unique genres
    all_genres = []
    for genres_list in df['Genres']:
        if isinstance(genres_list, list):
            for genre in genres_list:
                # Extract genre name (remove # and numbers)
                genre_clean = genre.strip().split(' in ')[-1].split(' (')[0].strip()
                if genre_clean and len(genre_clean) > 2:
                    all_genres.append(genre_clean)
    
    return df, all_genres

def main():
    st.title("📊 Easy Level Questions")
    st.markdown("---")
    
    # Load data
    df = load_data()
    
    if df.empty:
        st.error("No data available. Please ensure data files are in the correct location.")
        return
    
    # Sidebar filters
    st.sidebar.header("🔍 Filters")
    
    # Question selection
    question = st.sidebar.selectbox(
        "Select Question:",
        [
            "1. Most Popular Genres",
            "2. Highest-Rated Authors",
            "3. Rating Distribution",
            "4. Publication Year Trends",
            "5. Ratings vs Review Counts"
        ]
    )
    
    st.header(question)
    st.markdown("---")
    
    # Question 1: Most Popular Genres
    if "1. Most Popular Genres" in question:
        st.subheader("What are the most popular genres in the dataset?")
        
        df_with_genres, all_genres = extract_genres(df)
        
        if all_genres:
            genre_counts = pd.Series(all_genres).value_counts()
            
            # Default to top 10 if no limit specified
            num_genres = st.sidebar.slider("Number of genres to display", 5, 50, 10, 5)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write(f"**Top {num_genres} Most Popular Genres:**")
                top_genres_series = genre_counts.head(num_genres)
                top_genres_df = top_genres_series.reset_index()
                # Fix column names properly
                if len(top_genres_df.columns) == 2:
                    top_genres_df.columns = ['Genre', 'Count']
                else:
                    # Handle different column naming
                    top_genres_df = pd.DataFrame({
                        'Genre': top_genres_df.iloc[:, 0],
                        'Count': top_genres_df.iloc[:, 1] if len(top_genres_df.columns) > 1 else top_genres_series.values
                    })
                st.dataframe(top_genres_df, use_container_width=True)
                
                # Summary
                st.write("**Summary:**")
                st.metric("Total Unique Genres", len(set(all_genres)))
                if len(top_genres_df) > 0:
                    try:
                        st.metric("Most Popular Genre", f"{top_genres_df.iloc[0]['Genre']} ({int(top_genres_df.iloc[0]['Count'])} books)")
                    except:
                        st.metric("Most Popular Genre", f"{top_genres_df.iloc[0]['Genre']}")
            
            with col2:
                # Visualization removed - showing additional statistics instead
                st.write("**Genre Statistics:**")
                st.write(f"- **Total Genres Found**: {len(set(all_genres))}")
                st.write(f"- **Top Genre**: {top_genres_df.iloc[0]['Genre'] if len(top_genres_df) > 0 else 'N/A'}")
                st.write(f"- **Top Genre Count**: {int(top_genres_df.iloc[0]['Count']) if len(top_genres_df) > 0 else 0} books")
                if len(top_genres_df) > 1:
                    st.write(f"- **Second Most Popular**: {top_genres_df.iloc[1]['Genre']} ({int(top_genres_df.iloc[1]['Count'])} books)")
        else:
            st.warning("Genre information not available in the dataset.")
    
    # Question 2: Highest-Rated Authors
    elif "2. Highest-Rated Authors" in question:
        st.subheader("Which authors have the highest-rated books?")
        
        # Clean author and rating data
        author_ratings = df.groupby('Author').agg({
            'Rating': ['mean', 'count']
        }).reset_index()
        author_ratings.columns = ['Author', 'Avg_Rating', 'Book_Count']
        
        # Filter authors with at least 2 books
        min_books = st.sidebar.slider("Minimum books per author", 1, 10, 2, 1)
        author_ratings = author_ratings[author_ratings['Book_Count'] >= min_books]
        author_ratings = author_ratings.sort_values('Avg_Rating', ascending=False)
        
        # Default to top 10 if no limit specified
        num_authors = st.sidebar.slider("Number of authors to display", 5, 50, 10, 5)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**Top {num_authors} Highest-Rated Authors (min {min_books} books):**")
            top_authors = author_ratings.head(num_authors)
            st.dataframe(
                top_authors[['Author', 'Avg_Rating', 'Book_Count']].round(2),
                use_container_width=True
            )
            
            # Summary
            st.write("**Summary:**")
            st.metric("Total Authors Analyzed", len(author_ratings))
            if len(top_authors) > 0:
                st.metric("Highest Rated Author", f"{top_authors.iloc[0]['Author']} ({top_authors.iloc[0]['Avg_Rating']:.2f} ⭐)")
        
        with col2:
            # Visualization removed - showing additional statistics instead
            st.write("**Author Statistics:**")
            if len(top_authors) > 0:
                st.write(f"- **Highest Rated**: {top_authors.iloc[0]['Author']} ({top_authors.iloc[0]['Avg_Rating']:.2f} ⭐)")
                st.write(f"- **Books by Top Author**: {int(top_authors.iloc[0]['Book_Count'])} books")
                if len(top_authors) > 1:
                    st.write(f"- **Second Highest**: {top_authors.iloc[1]['Author']} ({top_authors.iloc[1]['Avg_Rating']:.2f} ⭐)")
                avg_rating_all = top_authors['Avg_Rating'].mean()
                st.write(f"- **Average Rating (Top {num_authors})**: {avg_rating_all:.2f} ⭐")
    
    # Question 3: Rating Distribution
    elif "3. Rating Distribution" in question:
        st.subheader("What is the average rating distribution across books?")
        
        rating_col = 'Rating'
        if rating_col not in df.columns:
            rating_col = df.columns[df.columns.str.contains('Rating', case=False)][0]
        
        ratings = df[rating_col].dropna()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Rating Statistics:**")
            stats = {
                'Mean': ratings.mean(),
                'Median': ratings.median(),
                'Std Dev': ratings.std(),
                'Min': ratings.min(),
                'Max': ratings.max(),
                'Total Books': len(ratings)
            }
            for key, value in stats.items():
                st.metric(key, f"{value:.2f}" if isinstance(value, float) else value)
            
            # Rating categories
            st.write("**Rating Categories:**")
            rating_categories = {
                'Excellent (4.5-5.0)': len(ratings[(ratings >= 4.5) & (ratings <= 5.0)]),
                'Good (4.0-4.5)': len(ratings[(ratings >= 4.0) & (ratings < 4.5)]),
                'Average (3.5-4.0)': len(ratings[(ratings >= 3.5) & (ratings < 4.0)]),
                'Below Average (<3.5)': len(ratings[ratings < 3.5])
            }
            for category, count in rating_categories.items():
                percentage = (count / len(ratings)) * 100
                st.write(f"- **{category}**: {count} books ({percentage:.1f}%)")
        
        with col2:
            # Visualization removed - showing detailed statistics instead
            st.write("**Rating Distribution Details:**")
            st.write(f"- **Mean Rating**: {ratings.mean():.2f} ⭐")
            st.write(f"- **Median Rating**: {ratings.median():.2f} ⭐")
            st.write(f"- **Standard Deviation**: {ratings.std():.2f}")
            st.write(f"- **Rating Range**: {ratings.min():.2f} - {ratings.max():.2f}")
            
            # Show quartiles
            q25 = ratings.quantile(0.25)
            q75 = ratings.quantile(0.75)
            st.write(f"- **25th Percentile**: {q25:.2f} ⭐")
            st.write(f"- **75th Percentile**: {q75:.2f} ⭐")
            st.write(f"- **Interquartile Range**: {q75 - q25:.2f}")
        
        # Additional insights
        st.write("**Key Insights:**")
        st.markdown(f"""
        - **Distribution Shape**: {'Right-skewed' if ratings.mean() > ratings.median() else 'Left-skewed' if ratings.mean() < ratings.median() else 'Symmetric'}
        - **Most Common Rating Range**: {rating_categories[max(rating_categories, key=rating_categories.get)]} books fall in the most common category
        - **Quality Indicator**: {len(ratings[ratings >= 4.0])} books ({len(ratings[ratings >= 4.0])/len(ratings)*100:.1f}%) have ratings ≥ 4.0 (Good or Excellent)
        """)
    
    # Question 4: Publication Year Trends
    elif "4. Publication Year Trends" in question:
        st.subheader("Are there trends in publication years for popular books?")
        
        st.info("⚠️ Publication year information is not directly available in the dataset. "
                "This analysis would require additional data processing or external data sources.")
        
        # Alternative: Analyze by rating trends over book order/index
        st.write("**Alternative Analysis: Rating Trends by Book Popularity**")
        
        rating_col = 'Rating'
        # Find review column (handle variations)
        review_col = None
        for col in df.columns:
            if 'review' in col.lower() and 'number' in col.lower():
                review_col = col
                break
        
        if review_col and review_col in df.columns:
            df_sorted = df.sort_values(review_col, ascending=False)
            df_sorted['Rank'] = range(1, len(df_sorted) + 1)
            
            # Visualization removed - showing summary statistics instead
            plot_data = df_sorted[df_sorted[rating_col].notna()].copy()
            if len(plot_data) > 0:
                st.write("**Key Insights:**")
                col1, col2, col3 = st.columns(3)
                with col1:
                    try:
                        st.metric("Top Rated Book", f"{plot_data[rating_col].max():.2f} ⭐")
                    except:
                        pass
                with col2:
                    try:
                        st.metric("Average Rating", f"{plot_data[rating_col].mean():.2f} ⭐")
                    except:
                        pass
                with col3:
                    st.metric("Total Books Analyzed", len(plot_data))
                
                st.write("**Summary Statistics:**")
                try:
                    if review_col and review_col in df_sorted.columns:
                        st.dataframe(df_sorted[[rating_col, review_col]].describe(), use_container_width=True)
                    else:
                        st.dataframe(df_sorted[[rating_col]].describe(), use_container_width=True)
                except:
                    pass
    
    # Question 5: Ratings vs Review Counts
    elif "5. Ratings vs Review Counts" in question:
        st.subheader("How do ratings vary between books with different review counts?")
        
        rating_col = 'Rating'
        # Find review column (handle variations)
        review_col = None
        for col in df.columns:
            if 'review' in col.lower() and 'number' in col.lower():
                review_col = col
                break
        
        if review_col and review_col in df.columns:
            # Clean data
            df_clean = df[[rating_col, review_col]].dropna()
            
            # Create review count bins
            df_clean['Review_Category'] = pd.cut(
                df_clean[review_col],
                bins=[0, 100, 500, 1000, 5000, float('inf')],
                labels=['0-100', '100-500', '500-1K', '1K-5K', '5K+']
            )
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Average Rating by Review Count Category:**")
                category_stats = df_clean.groupby('Review_Category').agg({
                    rating_col: ['mean', 'count', 'std']
                }).round(2)
                category_stats.columns = ['Avg_Rating', 'Count', 'Std_Dev']
                st.dataframe(category_stats, use_container_width=True)
                
                # Show sample books from each category (default 10 per category)
                st.write("**Sample Books by Category (Top 10 per category):**")
                for category in category_stats.index:
                    category_books = df_clean[df_clean['Review_Category'] == category].nlargest(10, rating_col)
                    if len(category_books) > 0:
                        with st.expander(f"Category: {category} ({len(df_clean[df_clean['Review_Category'] == category])} books)"):
                            merged_sample = df.loc[category_books.index, ['Book Name', 'Author', rating_col, review_col]]
                            st.dataframe(merged_sample.round(2), use_container_width=True)
            
            with col2:
                # Visualization removed - showing summary statistics instead
                st.write("**Summary Statistics:**")
                st.write(f"- **Highest Rated Category**: {category_stats.loc[category_stats['Avg_Rating'].idxmax()].name} ({category_stats['Avg_Rating'].max():.2f} ⭐)")
                st.write(f"- **Most Books**: {category_stats.loc[category_stats['Count'].idxmax()].name} ({int(category_stats['Count'].max())} books)")
                st.write(f"- **Total Categories**: {len(category_stats)}")
                st.dataframe(category_stats, use_container_width=True)
            
            # Scatter plot removed - showing correlation analysis instead
            plot_data = df_clean[(df_clean[review_col] > 0) & (df_clean[rating_col] > 0)].copy()
            if len(plot_data) > 0:
                try:
                    correlation = plot_data[rating_col].corr(plot_data[review_col])
                    if pd.notna(correlation):
                        st.metric("Correlation Coefficient", f"{correlation:.3f}")
                        if correlation > 0.3:
                            st.success("✅ Strong positive correlation - more reviews tend to have higher ratings!")
                        elif correlation > 0.1:
                            st.info("ℹ️ Moderate correlation - reviews and ratings are somewhat related")
                        else:
                            st.warning("⚠️ Weak correlation - review count may not strongly predict rating")
                except:
                    pass
        else:
            st.warning("Review count data not available.")

if __name__ == "__main__":
    main()

