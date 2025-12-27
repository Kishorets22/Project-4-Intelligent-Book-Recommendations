"""
Streamlit Application for Book Recommendation System
Main entry point for the web interface
"""

import streamlit as st
import pandas as pd
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Intelligent Book Recommendations",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_data_summary():
    """Load data summary for homepage"""
    try:
        raw_path = Path(__file__).parent.parent / 'data' / 'raw'
        catalog_df = pd.read_csv(raw_path / 'Audible_Catlog.csv')
        return len(catalog_df), catalog_df['Author'].nunique() if 'Author' in catalog_df.columns else 0
    except:
        return 0, 0

def main():
    st.title("📚 Intelligent Book Recommendation System")
    st.markdown("---")
    
    # Load summary stats
    total_books, total_authors = load_data_summary()
    
    # Hero section
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📚 Total Books", f"{total_books:,}")
    with col2:
        st.metric("✍️ Authors", f"{total_authors:,}")
    with col3:
        st.metric("🎯 Recommendation Models", "3")
    
    st.markdown("---")
    
    st.markdown("""
    ### Welcome to the Book Recommendation System! 🎉
    
    This comprehensive application provides personalized book recommendations using advanced 
    machine learning techniques including NLP, clustering, and multiple recommendation algorithms.
    """)
    
    # Features section
    st.header("✨ Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **📊 Easy Level Questions**
        - Most popular genres
        - Highest-rated authors
        - Rating distributions
        - Publication trends
        - Ratings vs review counts
        """)
        
        st.markdown("""
        **🔬 Medium Level Questions**
        - Books clustered together
        - Genre similarity effects
        - Author popularity impact
        - Feature combination analysis
        """)
    
    with col2:
        st.markdown("""
        **🎯 Scenario-Based Questions**
        - Science fiction recommendations
        - Thriller recommendations
        - Hidden gems discovery
        """)
        
        st.markdown("""
        **🔍 Recommendation System**
        - Content-based filtering
        - Author-based recommendations
        - High-rated books
        - Genre-based search
        """)
    
    st.markdown("---")
    
    # Navigation guide
    st.header("🚀 Getting Started")
    
    st.markdown("""
    **Navigate through the pages using the sidebar to explore:**
    
    1. **📊 Easy Level Questions** - Basic analytical insights about the dataset
    2. **🔬 Medium Level Questions** - Advanced analysis combining models and features
    3. **🎯 Scenario-Based Questions** - Real-world recommendation scenarios
    4. **🔍 Recommendation System** - Interactive book recommendation interface
    
    **Use the sidebar menu** (☰) to switch between different sections and explore all the questions!
    """)
    
    # Quick stats
    st.markdown("---")
    st.header("📈 Quick Statistics")
    
    try:
        raw_path = Path(__file__).parent.parent / 'data' / 'raw'
        catalog_df = pd.read_csv(raw_path / 'Audible_Catlog.csv')
        
        if 'Rating' in catalog_df.columns:
            avg_rating = catalog_df['Rating'].mean()
            st.metric("Average Book Rating", f"{avg_rating:.2f} ⭐")
        
        if 'Number of Reviews' in catalog_df.columns:
            total_reviews = catalog_df['Number of Reviews'].sum()
            st.metric("Total Reviews", f"{total_reviews:,.0f}")
    except:
        pass
    
    st.markdown("---")
    st.info("💡 **Tip:** Start by exploring the Easy Level Questions to understand the dataset, then move to more advanced analyses!")

if __name__ == "__main__":
    main()

