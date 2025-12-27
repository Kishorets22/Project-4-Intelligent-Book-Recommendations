"""
Scenario-Based Questions Page
Answers specific recommendation scenarios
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
    page_title="Scenario-Based Questions",
    page_icon="🎯",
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

def extract_genres(df):
    """Extract genres from Ranks and Genre column"""
    if 'Ranks and Genre' not in df.columns:
        return df, []
    
    df = df.copy()
    df['Genres'] = df['Ranks and Genre'].apply(
        lambda x: str(x).split(',') if pd.notna(x) else []
    )
    
    all_genres = []
    for genres_list in df['Genres']:
        if isinstance(genres_list, list):
            for genre in genres_list:
                genre_clean = genre.strip().split(' in ')[-1].split(' (')[0].strip()
                if genre_clean and len(genre_clean) > 2:
                    all_genres.append(genre_clean.lower())
    
    return df, all_genres

def recommend_by_genre(df, genre_keyword, top_n=5):
    """Recommend books by genre"""
    df_with_genres, all_genres = extract_genres(df)
    
    # Filter books with matching genre
    matching_books = df_with_genres[
        df_with_genres['Genres'].apply(
            lambda x: any(genre_keyword.lower() in str(g).lower() for g in x) if isinstance(x, list) else False
        )
    ]
    
    # Sort by rating and reviews
    if 'Rating' in matching_books.columns and 'Number of Reviews' in matching_books.columns:
        matching_books = matching_books.sort_values(
            by=['Rating', 'Number of Reviews'],
            ascending=[False, False]
        )
    
    return matching_books.head(top_n)

def recommend_similar_books(df, book_name, top_n=5):
    """Recommend similar books based on content"""
    if 'Description' not in df.columns:
        return pd.DataFrame()
    
    # Find the book
    book_idx = df[df['Book Name'].str.contains(book_name, case=False, na=False)].index
    
    if len(book_idx) == 0:
        return pd.DataFrame()
    
    book_idx = book_idx[0]
    
    # Prepare text features
    df_clean = df[['Book Name', 'Description']].copy()
    df_clean['Text'] = df_clean['Book Name'].fillna('') + ' ' + df_clean['Description'].fillna('')
    df_clean['Text'] = df_clean['Text'].fillna('')
    
    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
    try:
        tfidf_matrix = vectorizer.fit_transform(df_clean['Text'])
        
        # Calculate similarity
        similarities = cosine_similarity(tfidf_matrix[book_idx:book_idx+1], tfidf_matrix).flatten()
        
        # Get top similar books (excluding the book itself)
        similar_indices = np.argsort(similarities)[::-1][1:top_n+1]
        
        return df.iloc[similar_indices]
    except:
        return pd.DataFrame()

def find_hidden_gems(df, min_rating=4.0, max_reviews=1000, top_n=10):
    """Find highly rated books with low popularity"""
    if 'Rating' not in df.columns or 'Number of Reviews' not in df.columns:
        return pd.DataFrame()
    
    gems = df[
        (df['Rating'] >= min_rating) & 
        (df['Number of Reviews'] <= max_reviews)
    ].copy()
    
    gems = gems.sort_values(by=['Rating', 'Number of Reviews'], ascending=[False, True])
    
    return gems.head(top_n)

def main():
    st.title("🎯 Scenario-Based Questions")
    st.markdown("---")
    
    # Load data
    df = load_data()
    
    if df.empty:
        st.error("No data available. Please ensure data files are in the correct location.")
        return
    
    # Sidebar
    st.sidebar.header("🎯 Scenario Selection")
    
    scenario = st.sidebar.selectbox(
        "Select Scenario:",
        [
            "1. Science Fiction Recommendations",
            "2. Thriller Recommendations",
            "3. Hidden Gems Discovery"
        ]
    )
    
    st.header(scenario)
    st.markdown("---")
    
    # Scenario 1: Science Fiction Recommendations
    if "1. Science Fiction" in scenario:
        st.subheader("A new user likes science fiction books. Which top 5 books should be recommended?")
        
        st.write("**Top 5 Science Fiction Book Recommendations:**")
        
        # Search for science fiction books
        sci_fi_keywords = ['science fiction', 'sci-fi', 'fantasy', 'futuristic', 'space', 'future']
        
        recommendations = pd.DataFrame()
        for keyword in sci_fi_keywords:
            recs = recommend_by_genre(df, keyword, top_n=10)
            if not recs.empty:
                recommendations = pd.concat([recommendations, recs])
        
        if recommendations.empty:
            # Fallback: search in descriptions
            if 'Description' in df.columns:
                sci_fi_books = df[
                    df['Description'].str.contains('science|fiction|future|space', case=False, na=False)
                ]
                if 'Rating' in sci_fi_books.columns:
                    sci_fi_books = sci_fi_books.sort_values('Rating', ascending=False)
                recommendations = sci_fi_books.head(5)
        
        if not recommendations.empty:
            # Remove duplicates and get top 5
            recommendations = recommendations.drop_duplicates(subset=['Book Name'])
            recommendations = recommendations.head(5)
            
            for idx, (_, book) in enumerate(recommendations.iterrows(), 1):
                with st.expander(f"📖 {idx}. {book.get('Book Name', 'Unknown')}"):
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
                            st.write(f"**Description:** {str(book['Description'])[:200]}...")
        else:
            st.warning("No science fiction books found. Try adjusting search criteria.")
    
    # Scenario 2: Thriller Recommendations
    elif "2. Thriller" in scenario:
        st.subheader("For a user who has previously rated thrillers highly, recommend similar books.")
        
        # Let user select a thriller book
        thriller_keywords = ['thriller', 'mystery', 'suspense', 'crime']
        
        thriller_books = pd.DataFrame()
        for keyword in thriller_keywords:
            recs = recommend_by_genre(df, keyword, top_n=20)
            if not recs.empty:
                thriller_books = pd.concat([thriller_books, recs])
        
        if thriller_books.empty and 'Description' in df.columns:
            thriller_books = df[
                df['Description'].str.contains('thriller|mystery|suspense|crime', case=False, na=False)
            ]
            if 'Rating' in thriller_books.columns:
                thriller_books = thriller_books.sort_values('Rating', ascending=False)
        
        thriller_books = thriller_books.drop_duplicates(subset=['Book Name']).head(10)
        
        if not thriller_books.empty:
            st.write("**Select a thriller book you've read and enjoyed:**")
            selected_book = st.selectbox(
                "Choose a book:",
                thriller_books['Book Name'].tolist()
            )
            
            if st.button("Get Similar Recommendations"):
                st.write("**Similar Books You Might Like:**")
                
                similar = recommend_similar_books(df, selected_book, top_n=5)
                
                if not similar.empty:
                    for idx, (_, book) in enumerate(similar.iterrows(), 1):
                        with st.expander(f"📖 {idx}. {book.get('Book Name', 'Unknown')}"):
                            col1, col2 = st.columns(2)
                            with col1:
                                st.write(f"**Author:** {book.get('Author', 'Unknown')}")
                                st.write(f"**Rating:** ⭐ {book.get('Rating', 'N/A')}")
                            with col2:
                                reviews = book.get('Number of Reviews', 'N/A')
                                reviews_str = f"{reviews:.0f}" if isinstance(reviews, (int, float)) and pd.notna(reviews) else str(reviews)
                                st.write(f"**Reviews:** {reviews_str}")
                                if 'Description' in book and pd.notna(book['Description']):
                                    st.write(f"**Description:** {str(book['Description'])[:200]}...")
                else:
                    st.info("Finding similar books based on content similarity...")
        else:
            st.warning("No thriller books found in the dataset.")
    
    # Scenario 3: Hidden Gems
    elif "3. Hidden Gems" in scenario:
        st.subheader("Identify books that are highly rated but have low popularity to recommend hidden gems.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            min_rating = st.slider("Minimum Rating", 3.0, 5.0, 4.0, 0.1)
        
        with col2:
            max_reviews = st.slider("Maximum Reviews (Low Popularity)", 100, 5000, 1000, 100)
        
        if st.button("Find Hidden Gems"):
            gems = find_hidden_gems(df, min_rating=min_rating, max_reviews=max_reviews, top_n=10)
            
            if not gems.empty:
                st.success(f"✨ Found {len(gems)} hidden gems!")
                
                for idx, (_, book) in enumerate(gems.iterrows(), 1):
                    with st.expander(f"💎 {idx}. {book.get('Book Name', 'Unknown')}"):
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.write(f"**Author:** {book.get('Author', 'Unknown')}")
                            st.write(f"**Rating:** ⭐ {book.get('Rating', 'N/A')}")
                        with col2:
                            reviews = book.get('Number of Reviews', 'N/A')
                            reviews_str = f"{reviews:.0f}" if isinstance(reviews, (int, float)) and pd.notna(reviews) else str(reviews)
                            st.write(f"**Reviews:** {reviews_str}")
                            st.write(f"**Price:** ₹{book.get('Price', 'N/A')}")
                        with col3:
                            if 'Description' in book and pd.notna(book['Description']):
                                st.write(f"**Description:** {str(book['Description'])[:300]}...")
            else:
                st.warning("No hidden gems found with the current criteria. Try adjusting the filters.")

if __name__ == "__main__":
    main()

