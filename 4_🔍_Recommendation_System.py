"""
Main Recommendation System Page
Interactive book recommendation interface
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / 'src'))

# Page config
st.set_page_config(
    page_title="Recommendation System",
    page_icon="🔍",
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
def build_content_based_model(df):
    """Build content-based recommendation model"""
    if 'Description' not in df.columns:
        return None, None
    
    df_clean = df[['Book Name', 'Description', 'Author']].copy()
    df_clean['Text'] = df_clean['Book Name'].fillna('') + ' ' + df_clean['Description'].fillna('')
    df_clean['Text'] = df_clean['Text'].fillna('')
    
    vectorizer = TfidfVectorizer(max_features=500, stop_words='english', ngram_range=(1, 2))
    try:
        tfidf_matrix = vectorizer.fit_transform(df_clean['Text'])
        return tfidf_matrix, vectorizer
    except:
        return None, None

def get_recommendations_content_based(df, book_name, tfidf_matrix, vectorizer, top_n=5):
    """Get content-based recommendations"""
    book_idx = df[df['Book Name'].str.contains(book_name, case=False, na=False)].index
    
    if len(book_idx) == 0:
        return pd.DataFrame()
    
    book_idx = book_idx[0]
    
    similarities = cosine_similarity(tfidf_matrix[book_idx:book_idx+1], tfidf_matrix).flatten()
    similar_indices = np.argsort(similarities)[::-1][1:top_n+1]
    
    return df.iloc[similar_indices]

def get_recommendations_by_author(df, author_name, top_n=5):
    """Get recommendations by same author"""
    author_books = df[df['Author'].str.contains(author_name, case=False, na=False)]
    
    if 'Rating' in author_books.columns:
        author_books = author_books.sort_values('Rating', ascending=False)
    
    return author_books.head(top_n)

def get_recommendations_by_rating(df, min_rating=4.0, top_n=5):
    """Get recommendations by rating"""
    if 'Rating' not in df.columns:
        return pd.DataFrame()
    
    high_rated = df[df['Rating'] >= min_rating].copy()
    
    if 'Number of Reviews' in high_rated.columns:
        high_rated = high_rated.sort_values(
            by=['Rating', 'Number of Reviews'],
            ascending=[False, False]
        )
    
    return high_rated.head(top_n)

def main():
    st.title("🔍 Book Recommendation System")
    st.markdown("---")
    
    # Load data
    df = load_data()
    
    if df.empty:
        st.error("No data available. Please ensure data files are in the correct location.")
        return
    
    # Build model
    tfidf_matrix, vectorizer = build_content_based_model(df)
    
    # Sidebar
    st.sidebar.header("🔍 Search Options")
    
    search_type = st.sidebar.radio(
        "Search by:",
        ["Book Title", "Author Name", "High Ratings", "Genre"]
    )
    
    # Main content area
    if search_type == "Book Title":
        st.subheader("📖 Search by Book Title")
        
        # Book search
        book_names = df['Book Name'].dropna().unique().tolist()
        selected_book = st.selectbox("Select a book you've read:", book_names[:100])
        
        num_recommendations = st.slider("Number of recommendations", 3, 10, 5)
        
        if st.button("Get Recommendations"):
            if tfidf_matrix is not None and vectorizer is not None:
                recommendations = get_recommendations_content_based(
                    df, selected_book, tfidf_matrix, vectorizer, top_n=num_recommendations
                )
                
                if not recommendations.empty:
                    st.success(f"✨ Found {len(recommendations)} recommendations!")
                    
                    for idx, (_, book) in enumerate(recommendations.iterrows(), 1):
                        with st.expander(f"📚 {idx}. {book.get('Book Name', 'Unknown')}"):
                            col1, col2 = st.columns(2)
                            with col1:
                                st.write(f"**Author:** {book.get('Author', 'Unknown')}")
                                st.write(f"**Rating:** ⭐ {book.get('Rating', 'N/A')}")
                                reviews = book.get('Number of Reviews', 'N/A')
                                reviews_str = f"{reviews:.0f}" if isinstance(reviews, (int, float)) and pd.notna(reviews) else str(reviews)
                                st.write(f"**Reviews:** {reviews_str}")
                            with col2:
                                st.write(f"**Price:** ₹{book.get('Price', 'N/A')}")
                                if 'Description' in book and pd.notna(book['Description']):
                                    st.write(f"**Description:** {str(book['Description'])[:300]}...")
                else:
                    st.warning("No recommendations found.")
            else:
                st.warning("Content-based model not available. Description data may be missing.")
    
    elif search_type == "Author Name":
        st.subheader("✍️ Search by Author")
        
        authors = df['Author'].dropna().unique().tolist()
        selected_author = st.selectbox("Select an author:", sorted(authors)[:100])
        
        num_recommendations = st.slider("Number of recommendations", 3, 10, 5)
        
        if st.button("Get Recommendations"):
            recommendations = get_recommendations_by_author(df, selected_author, top_n=num_recommendations)
            
            if not recommendations.empty:
                st.success(f"✨ Found {len(recommendations)} books by {selected_author}!")
                
                for idx, (_, book) in enumerate(recommendations.iterrows(), 1):
                    with st.expander(f"📚 {idx}. {book.get('Book Name', 'Unknown')}"):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write(f"**Rating:** ⭐ {book.get('Rating', 'N/A')}")
                            st.write(f"**Reviews:** {book.get('Number of Reviews', 'N/A'):.0f}")
                        with col2:
                            st.write(f"**Price:** ₹{book.get('Price', 'N/A')}")
                            if 'Description' in book and pd.notna(book['Description']):
                                st.write(f"**Description:** {str(book['Description'])[:300]}...")
            else:
                st.warning("No books found for this author.")
    
    elif search_type == "High Ratings":
        st.subheader("⭐ Search by High Ratings")
        
        min_rating = st.slider("Minimum Rating", 3.0, 5.0, 4.0, 0.1)
        num_recommendations = st.slider("Number of recommendations", 5, 20, 10)
        
        if st.button("Get Recommendations"):
            recommendations = get_recommendations_by_rating(df, min_rating=min_rating, top_n=num_recommendations)
            
            if not recommendations.empty:
                st.success(f"✨ Found {len(recommendations)} highly-rated books!")
                
                # Display in columns
                cols = st.columns(2)
                for idx, (_, book) in enumerate(recommendations.iterrows()):
                    with cols[idx % 2]:
                        st.markdown(f"**{idx+1}. {book.get('Book Name', 'Unknown')}**")
                        st.write(f"Author: {book.get('Author', 'Unknown')}")
                        st.write(f"Rating: ⭐ {book.get('Rating', 'N/A')}")
                        reviews = book.get('Number of Reviews', 'N/A')
                        reviews_str = f"{reviews:.0f}" if isinstance(reviews, (int, float)) and pd.notna(reviews) else str(reviews)
                        st.write(f"Reviews: {reviews_str}")
                        st.markdown("---")
            else:
                st.warning("No books found with the specified rating.")
    
    elif search_type == "Genre":
        st.subheader("📚 Search by Genre")
        
        genre_input = st.text_input("Enter genre (e.g., fiction, mystery, fantasy):")
        num_recommendations = st.slider("Number of recommendations", 5, 20, 10)
        
        if st.button("Get Recommendations") and genre_input:
            # Search in genres column
            if 'Ranks and Genre' in df.columns:
                matching_books = df[
                    df['Ranks and Genre'].str.contains(genre_input, case=False, na=False)
                ]
                
                if 'Rating' in matching_books.columns:
                    matching_books = matching_books.sort_values('Rating', ascending=False)
                
                recommendations = matching_books.head(num_recommendations)
                
                if not recommendations.empty:
                    st.success(f"✨ Found {len(recommendations)} {genre_input} books!")
                    
                    for idx, (_, book) in enumerate(recommendations.iterrows(), 1):
                        with st.expander(f"📚 {idx}. {book.get('Book Name', 'Unknown')}"):
                            col1, col2 = st.columns(2)
                            with col1:
                                st.write(f"**Author:** {book.get('Author', 'Unknown')}")
                                st.write(f"**Rating:** ⭐ {book.get('Rating', 'N/A')}")
                            with col2:
                                reviews = book.get('Number of Reviews', 'N/A')
                                reviews_str = f"{reviews:.0f}" if isinstance(reviews, (int, float)) and pd.notna(reviews) else str(reviews)
                                st.write(f"**Reviews:** {reviews_str}")
                                st.write(f"**Price:** ₹{book.get('Price', 'N/A')}")
                else:
                    st.warning(f"No {genre_input} books found.")
            else:
                st.warning("Genre information not available in the dataset.")

if __name__ == "__main__":
    main()

