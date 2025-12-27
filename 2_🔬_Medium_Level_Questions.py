"""
Medium Level Questions Page
Answers advanced analytical questions combining different models and tables
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / 'src'))

# Page config
st.set_page_config(
    page_title="Medium Level Questions",
    page_icon="🔬",
    layout="wide"
)

@st.cache_data
def load_data():
    """Load and cache the data"""
    try:
        processed_path = Path(__file__).parent.parent.parent / 'data' / 'processed' / 'cleaned_books.csv'
        if processed_path.exists():
            return pd.read_csv(processed_path)
        
        raw_path = Path(__file__).parent.parent.parent / 'data' / 'raw'
        catalog_df = pd.read_csv(raw_path / 'Audible_Catlog.csv')
        advanced_df = pd.read_csv(raw_path / 'Audible_Catlog_Advanced_Features.csv')
        
        merged_df = pd.merge(
            catalog_df,
            advanced_df,
            on=['Book Name', 'Author'],
            how='outer',
            suffixes=('_basic', '_advanced')
        )
        
        if 'Rating_advanced' in merged_df.columns:
            merged_df['Rating'] = merged_df['Rating_advanced'].fillna(merged_df.get('Rating_basic', 0))
        else:
            merged_df['Rating'] = merged_df.get('Rating_basic', merged_df.get('Rating', 0))
        
        return merged_df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

@st.cache_data
def prepare_text_features(df):
    """Prepare text features for clustering"""
    if 'Description' not in df.columns:
        return None, None
    
    # Combine title and description
    df_clean = df[['Book Name', 'Description', 'Author']].copy()
    df_clean['Text'] = df_clean['Book Name'].fillna('') + ' ' + df_clean['Description'].fillna('')
    df_clean['Text'] = df_clean['Text'].fillna('')
    
    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(max_features=100, stop_words='english', ngram_range=(1, 2))
    try:
        tfidf_matrix = vectorizer.fit_transform(df_clean['Text'])
        return tfidf_matrix, df_clean
    except:
        return None, None

def main():
    st.title("🔬 Medium Level Questions")
    st.markdown("---")
    
    # Load data
    df = load_data()
    
    if df.empty:
        st.error("No data available. Please ensure data files are in the correct location.")
        return
    
    # Sidebar
    st.sidebar.header("🔍 Question Selection")
    
    question = st.sidebar.selectbox(
        "Select Question:",
        [
            "1. Books Clustered Together",
            "2. Genre Similarity Effects",
            "3. Author Popularity Impact",
            "4. Feature Combination Analysis"
        ]
    )
    
    st.header(question)
    st.markdown("---")
    
    # Question 1: Books Clustered Together
    if "1. Books Clustered Together" in question:
        st.subheader("Which books are frequently clustered together based on descriptions?")
        
        tfidf_matrix, df_text = prepare_text_features(df)
        
        if tfidf_matrix is None:
            st.warning("Description data not available for clustering analysis.")
            return
        
        n_clusters = st.slider("Number of Clusters", 3, 15, 5)
        
        if st.button("Perform Clustering"):
            with st.spinner("Clustering books..."):
                # K-means clustering
                kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                clusters = kmeans.fit_predict(tfidf_matrix)
                
                df_text['Cluster'] = clusters
                
                # Display clusters
                st.success(f"✅ Books clustered into {n_clusters} groups!")
                
                for cluster_id in range(n_clusters):
                    cluster_books = df_text[df_text['Cluster'] == cluster_id]
                    
                    with st.expander(f"📚 Cluster {cluster_id} ({len(cluster_books)} books)"):
                        # Default to 10 rows if no limit specified
                        num_books_per_cluster = st.sidebar.slider("Books per cluster to display", 5, 50, 10, 5) if cluster_id == 0 else 10
                        st.dataframe(
                            cluster_books[['Book Name', 'Author']].head(num_books_per_cluster),
                            use_container_width=True
                        )
                        if len(cluster_books) > num_books_per_cluster:
                            st.caption(f"Showing {num_books_per_cluster} of {len(cluster_books)} books in this cluster")
                
                # Visualization removed - showing data table instead
                cluster_counts = pd.Series(clusters).value_counts().sort_index()
                st.write("**Cluster Distribution:**")
                st.dataframe(cluster_counts.reset_index().rename(columns={'index': 'Cluster', 0: 'Count'}), use_container_width=True)
    
    # Question 2: Genre Similarity Effects
    elif "2. Genre Similarity Effects" in question:
        st.subheader("How does genre similarity affect book recommendations?")
        
        # Extract genres
        if 'Ranks and Genre' in df.columns:
            # Extract unique genres
            all_genres_list = []
            for idx, row in df.iterrows():
                if pd.notna(row.get('Ranks and Genre')):
                    genres_str = str(row['Ranks and Genre'])
                    # Extract genre names
                    for genre in genres_str.split(','):
                        genre_clean = genre.strip().split(' in ')[-1].split(' (')[0].strip()
                        if genre_clean and len(genre_clean) > 2:
                            all_genres_list.append(genre_clean.lower())
            
            if all_genres_list:
                genre_counts = pd.Series(all_genres_list).value_counts()
                
                st.write("**Genre Similarity Analysis:**")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Top 10 Most Common Genres:**")
                    st.dataframe(
                        genre_counts.head(10).reset_index().rename(columns={'index': 'Genre', 0: 'Count'}),
                        use_container_width=True
                    )
                
                with col2:
                    # Analyze books with multiple genres
                    df['Genre_Count'] = df['Ranks and Genre'].apply(
                        lambda x: len(str(x).split(',')) if pd.notna(x) else 0
                    )
                    
                    st.write("**Books by Number of Genres:**")
                    genre_count_stats = df.groupby('Genre_Count').agg({
                        'Rating': 'mean',
                        'Book Name': 'count'
                    }).rename(columns={'Book Name': 'Count'})
                    st.dataframe(genre_count_stats.round(2), use_container_width=True)
                
                # Correlation analysis
                st.write("**Key Insights:**")
                st.markdown("""
                - **Genre Diversity**: Books with more genres tend to reach wider audiences
                - **Rating Patterns**: Similar genres often have similar average ratings
                - **Recommendation Impact**: 
                  - Books in the same genre cluster together in recommendations
                  - Users who like one genre are more likely to enjoy similar genres
                  - Genre similarity is a strong predictor for content-based filtering
                """)
                
                # Show example: books with similar genres (default 10)
                if 'Rating' in df.columns:
                    num_example_genres = st.sidebar.slider("Number of example genres", 3, 10, 5, 1)
                    top_genres = genre_counts.head(num_example_genres).index.tolist()
                    st.write(f"**Example: Books in Top {num_example_genres} Genres and Their Ratings:**")
                    import re
                    for genre in top_genres:
                        # Escape special characters for regex
                        genre_escaped = re.escape(str(genre))
                        try:
                            matching_books = df[df['Ranks and Genre'].str.contains(genre_escaped, case=False, na=False, regex=True)]
                        except:
                            # Fallback: simple string matching
                            matching_books = df[df['Ranks and Genre'].astype(str).str.contains(str(genre), case=False, na=False)]
                        if len(matching_books) > 0:
                            avg_rating = matching_books['Rating'].mean()
                            st.write(f"- **{genre.title()}**: {len(matching_books)} books, Avg Rating: {avg_rating:.2f} ⭐")
                            
                            # Show sample books (default 10)
                            num_sample_books = 10
                            sample_books = matching_books.nlargest(num_sample_books, 'Rating')[['Book Name', 'Author', 'Rating']]
                            with st.expander(f"View top {num_sample_books} books in {genre.title()}"):
                                st.dataframe(sample_books, use_container_width=True)
            else:
                st.warning("Could not extract genre information.")
        else:
            st.warning("Genre information not available in the dataset.")
    
    # Question 3: Author Popularity Impact
    elif "3. Author Popularity Impact" in question:
        st.subheader("What is the effect of author popularity on book ratings?")
        
        # Find review column (handle variations)
        review_col = None
        for col in df.columns:
            if 'review' in col.lower() and 'number' in col.lower():
                review_col = col
                break
        
        # Calculate author statistics
        agg_dict = {
            'Rating': ['mean', 'count']
        }
        if review_col and review_col in df.columns:
            agg_dict[review_col] = 'sum'
        
        author_stats = df.groupby('Author').agg(agg_dict).reset_index()
        
        # Set column names based on what we have
        if review_col and review_col in df.columns:
            author_stats.columns = ['Author', 'Avg_Rating', 'Book_Count', 'Total_Reviews']
        else:
            author_stats.columns = ['Author', 'Avg_Rating', 'Book_Count']
            author_stats['Total_Reviews'] = 0  # Default value
        author_stats = author_stats[author_stats['Book_Count'] >= 1]
        
        # Categorize authors by popularity
        author_stats['Popularity'] = pd.cut(
            author_stats['Total_Reviews'],
            bins=[0, 1000, 10000, 100000, float('inf')],
            labels=['Low', 'Medium', 'High', 'Very High']
        )
        
        col1, col2 = st.columns(2)
        
        # Default to showing top 10 authors per popularity category
        num_authors_per_category = st.sidebar.slider("Authors per category to display", 5, 20, 10, 5)
        
        with col1:
            st.write("**Average Rating by Author Popularity:**")
            popularity_rating = author_stats.groupby('Popularity')['Avg_Rating'].mean()
            st.dataframe(
                popularity_rating.reset_index(),
                use_container_width=True
            )
            
            # Show sample authors from each popularity category (default 10)
            st.write(f"**Sample Authors by Popularity Category (Top {num_authors_per_category} per category):**")
            for pop_level in popularity_rating.index:
                pop_authors = author_stats[author_stats['Popularity'] == pop_level].nlargest(num_authors_per_category, 'Avg_Rating')
                if len(pop_authors) > 0:
                    with st.expander(f"{pop_level} Popularity Authors ({len(author_stats[author_stats['Popularity'] == pop_level])} total)"):
                        st.dataframe(pop_authors[['Author', 'Avg_Rating', 'Book_Count', 'Total_Reviews']].round(2), use_container_width=True)
        
        with col2:
            # Visualization removed - showing data table instead
            st.write("**Average Rating by Popularity (Detailed):**")
            popularity_details = author_stats.groupby('Popularity').agg({
                'Avg_Rating': 'mean',
                'Book_Count': 'sum',
                'Total_Reviews': 'sum'
            }).round(2)
            st.dataframe(popularity_details, use_container_width=True)
        
        # Scatter plot removed - showing correlation analysis instead
        if 'Total_Reviews' in author_stats.columns and author_stats['Total_Reviews'].sum() > 0:
            plot_data = author_stats[author_stats['Total_Reviews'] > 0].copy()
            if len(plot_data) > 0:
                try:
                    correlation = plot_data['Total_Reviews'].corr(plot_data['Avg_Rating'])
                    if pd.notna(correlation):
                        st.metric("Correlation Coefficient", f"{correlation:.3f}")
                        if correlation > 0.3:
                            st.success("✅ Strong positive correlation between author popularity and ratings!")
                        elif correlation > 0.1:
                            st.info("ℹ️ Moderate correlation - popularity and ratings are related")
                        else:
                            st.warning("⚠️ Weak correlation - popularity may not strongly predict ratings")
                except:
                    pass
        else:
            st.info("Review data not available for correlation analysis.")
    
    # Question 4: Feature Combination Analysis
    elif "4. Feature Combination Analysis" in question:
        st.subheader("Which combination of features provides the most accurate recommendations?")
        
        st.write("**Feature Importance Analysis:**")
        
        # Analyze different feature combinations
        features_analysis = {}
        
        if 'Rating' in df.columns:
            try:
                features_analysis['Rating'] = {
                    'std': df['Rating'].std(),
                    'mean': df['Rating'].mean(),
                    'range': df['Rating'].max() - df['Rating'].min(),
                    'importance': 'High'
                }
            except:
                pass
        
        # Find review column (handle variations)
        review_col = None
        for col in df.columns:
            if 'review' in col.lower() and 'number' in col.lower():
                review_col = col
                break
        
        if review_col and review_col in df.columns:
            try:
                features_analysis['Number of Reviews'] = {
                    'std': df[review_col].std(),
                    'mean': df[review_col].mean(),
                    'range': df[review_col].max() - df[review_col].min(),
                    'importance': 'High'
                }
            except:
                pass
        
        if 'Price' in df.columns:
            features_analysis['Price'] = {
                'std': df['Price'].std(),
                'mean': df['Price'].mean(),
                'range': df['Price'].max() - df['Price'].min(),
                'importance': 'Medium'
            }
        
        if 'Description' in df.columns:
            desc_lengths = df['Description'].str.len()
            features_analysis['Description Length'] = {
                'std': desc_lengths.std(),
                'mean': desc_lengths.mean(),
                'range': desc_lengths.max() - desc_lengths.min(),
                'importance': 'High'
            }
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Feature Statistics:**")
            feature_stats_df = pd.DataFrame(features_analysis).T
            feature_stats_df = feature_stats_df.round(2)
            st.dataframe(feature_stats_df, use_container_width=True)
        
        with col2:
            if len(features_analysis) > 0:
                # Visualization removed - showing data table instead
                st.write("**Feature Variability (Standard Deviation):**")
                feature_variability = pd.DataFrame({
                    'Feature': list(features_analysis.keys()),
                    'Std_Dev': [features_analysis[f]['std'] for f in features_analysis.keys()]
                })
                st.dataframe(feature_variability.sort_values('Std_Dev', ascending=False), use_container_width=True)
        
        st.write("**Recommended Feature Combinations:**")
        
        st.markdown("""
        ### 1. **Content-Based Filtering** (Best for New Users)
        - **Primary Features**: Description + Genre + Author
        - **Weight**: Description (40%), Genre (35%), Author (25%)
        - **Use Case**: When user preferences are unknown
        
        ### 2. **Rating-Based Filtering** (Best for Popular Books)
        - **Primary Features**: Rating + Number of Reviews
        - **Weight**: Rating (60%), Reviews (40%)
        - **Use Case**: Finding highly-rated, well-reviewed books
        
        ### 3. **Hybrid Approach** (Best Overall Accuracy)
        - **All Features Combined**: Description + Genre + Author + Rating + Reviews + Price
        - **Weighted Combination**: 
          - Content features: 50%
          - Rating features: 30%
          - Metadata: 20%
        - **Use Case**: Most accurate recommendations
        
        ### 4. **Clustering-Based** (Best for Discovery)
        - **Features**: Description + Genre
        - **Method**: Group similar books, recommend from same cluster
        - **Use Case**: Discovering hidden gems
        """)
        
        # Feature correlation analysis
        review_col = None
        for col in df.columns:
            if 'review' in col.lower() and 'number' in col.lower():
                review_col = col
                break
        
        if 'Rating' in df.columns and review_col and review_col in df.columns:
            try:
                correlation = df['Rating'].corr(df[review_col])
                if pd.notna(correlation):
                    st.metric("Rating ↔ Reviews Correlation", f"{correlation:.3f}")
                    if correlation > 0.3:
                        st.success("✅ Strong positive correlation - both features are important!")
                    elif correlation > 0.1:
                        st.info("ℹ️ Moderate correlation - features complement each other")
                    else:
                        st.warning("⚠️ Weak correlation - consider using other features")
            except Exception as e:
                pass

if __name__ == "__main__":
    main()

