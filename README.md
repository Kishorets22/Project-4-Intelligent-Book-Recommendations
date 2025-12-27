# Intelligent Book Recommendation System

A comprehensive book recommendation system that uses NLP techniques, clustering algorithms, and multiple recommendation models to provide personalized book suggestions.

## Project Structure

```
Intelligent Book Recommendations/
│
├── data/                          # Data directory
│   ├── raw/                      # Original, unprocessed data
│   │   ├── Audible_Catlog.csv
│   │   └── Audible_Catlog_Advanced_Features.csv
│   ├── processed/                # Cleaned and processed data
│   └── interim/                  # Intermediate data files
│
├── notebooks/                     # Jupyter notebooks for analysis
│   ├── 01_data_preparation/      # Data loading, merging, cleaning
│   ├── 02_eda/                   # Exploratory Data Analysis
│   ├── 03_nlp_clustering/        # NLP processing and clustering
│   ├── 04_modeling/              # Model development
│   └── 05_evaluation/            # Model evaluation and comparison
│
├── src/                          # Source code modules
│   ├── data_processing/          # Data cleaning and preprocessing
│   ├── models/                   # Recommendation models
│   ├── nlp/                      # NLP feature extraction
│   └── utils/                    # Utility functions
│
├── app/                          # Streamlit application
│   └── main.py                   # Main Streamlit app file
│
├── config/                       # Configuration files
│   └── config.yaml               # Project configuration
│
├── results/                      # Output directory
│   ├── visualizations/           # Generated plots and charts
│   ├── models/                   # Saved trained models
│   └── metrics/                  # Evaluation metrics
│
├── requirements.txt              # Python dependencies
├── .gitignore                    # Git ignore file
└── README.md                     # Project documentation

```

## Features

### 1. Data Preparation
- Merge multiple datasets based on common attributes
- Handle missing values and inconsistencies
- Standardize formats for genres and ratings
- Remove duplicate records

### 2. Exploratory Data Analysis (EDA)
- Analyze book genres distribution
- Visualize ratings distribution
- Identify trends in publication years
- Analyze author popularity
- Explore relationships between features

### 3. NLP and Clustering
- Extract features from book titles and descriptions
- Apply clustering algorithms (K-means, DBSCAN)
- Group similar books based on content

### 4. Recommendation Models
- **Content-Based Filtering**: Recommendations based on book features
- **Clustering-Based Recommendations**: Suggestions from similar book clusters
- **Hybrid Approaches**: Combining multiple methods

### 5. Web Application
- User-friendly Streamlit interface
- Search by genre, author, or book title
- Personalized recommendations
- Interactive visualizations

## Installation

1. **Clone the repository:**
```bash
git clone <repository-url>
cd "Intelligent Book Recommendations"
```

2. **Create a virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Download NLTK data (if needed):**
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
```

5. **Add your data files:**
   - Place your CSV files in `data/raw/` directory:
     - `Audible_Catlog.csv`
     - `Audible_Catlog_Advanced_Features.csv`

## Usage

### Running the Streamlit App
```bash
streamlit run app/main.py
```

### Running Jupyter Notebooks
```bash
jupyter notebook
```

Navigate to the `notebooks/` directory and run notebooks in order:
1. `01_data_preparation/` - Prepare and clean data
2. `02_eda/` - Exploratory analysis
3. `03_nlp_clustering/` - NLP and clustering
4. `04_modeling/` - Build recommendation models
5. `05_evaluation/` - Evaluate and compare models

## Dataset Description

### Dataset 1: Audible_Catlog.csv
- Book Name
- Author
- Rating
- Number of Reviews
- Price

### Dataset 2: Audible_Catlog_Advanced_Features.csv
- Book Name
- Author
- Rating
- Number of Reviews
- Price
- Description
- Listening Time
- Ranks and Genre

## Key Questions Addressed

### Easy Level
- Most popular genres
- Highest-rated authors
- Average rating distribution
- Publication year trends
- Rating vs. review count relationships

### Medium Level
- Books clustered by descriptions
- Genre similarity effects
- Author popularity impact
- Feature combination analysis

### Scenario-Based
- Science fiction recommendations
- Thriller recommendations for thriller fans
- Hidden gems (high-rated, low-popularity books)

## Technologies Used

- **Python**: Core programming language
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Scikit-learn**: Machine learning models
- **NLTK/Spacy**: Natural language processing
- **Matplotlib/Seaborn/Plotly**: Data visualization
- **Streamlit**: Web application framework
- **Surprise**: Recommendation system library

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is open source and available under the MIT License.

## Author

Intelligent Book Recommendations Team


