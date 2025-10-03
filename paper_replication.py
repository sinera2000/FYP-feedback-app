# paper_replication.py
# This script replicates the methodology from the research paper to analyze feature importance.

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import re
import os
from dotenv import load_dotenv
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer, util
from catboost import CatBoostClassifier
import shap
import matplotlib.pyplot as plt
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk import pos_tag
from nltk.tokenize import word_tokenize

# --- Setup & Downloads ---
print("--- Preparing for Feature Importance Analysis ---")
load_dotenv()
# --- FIX: Directly and explicitly download all necessary NLTK models ---
print("⏳ Ensuring all NLTK data packages are downloaded...")
nltk.download('vader_lexicon', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
# Add the specific English tagger requested by the error message for robustness
nltk.download('averaged_perceptron_tagger_eng', quiet=True) 
print("✅ NLTK setup complete.")


# --- MongoDB Configuration ---
MONGO_URI = os.getenv("MONGO_CONNECTION_STRING")
if not MONGO_URI:
    raise Exception("MONGO_CONNECTION_STRING not found in .env file.")
DB_NAME = "InterviewBotDB"
COLLECTION_NAME = "questions"

def analyze_feature_importance():
    """Loads data, engineers features inspired by the paper, trains a model, and explains it with SHAP."""
    
    # --- 1. Load Data from MongoDB ---
    print("\n--- Step 1: Loading Data ---")
    try:
        client = MongoClient(MONGO_URI)
        db = client[DB_NAME]
        collection = db[COLLECTION_NAME]
        cursor = collection.find({})
        df = pd.DataFrame(list(cursor))
        client.close()
        if '_id' in df.columns:
            df.drop('_id', axis=1, inplace=True)
        print(f"✅ Successfully loaded {len(df)} rows from MongoDB.")
    except Exception as e:
        print(f"❌ Error fetching data from MongoDB: {e}")
        raise

    # --- 2. Feature Engineering (Inspired by the Research Paper) ---
    print("\n--- Step 2: Engineering Features ---")
    
    def preprocess_text(text):
        if not isinstance(text, str): text = str(text)
        return re.sub(r'[^\w\s]', '', text.lower())

    df['processed_user_answer'] = df['User Answer'].apply(preprocess_text)
    
    # Your original features
    print("⏳ Calculating original features...")
    sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
    ideal_embeddings = sbert_model.encode(df['Ideal Answer'].apply(preprocess_text).tolist())
    user_embeddings = sbert_model.encode(df['processed_user_answer'].tolist())
    df['similarity_score'] = util.cos_sim(ideal_embeddings, user_embeddings).diag().numpy()
    df['jaccard_score'] = df.apply(lambda row: len(set(row['processed_user_answer'].split()) & set(preprocess_text(row['Ideal Answer']).split())) / len(set(row['processed_user_answer'].split()) | set(preprocess_text(row['Ideal Answer']).split())), axis=1)
    df['word_count'] = df['processed_user_answer'].apply(lambda x: len(x.split()))

    # New features inspired by the paper
    print("⏳ Calculating new linguistic and sentiment features...")
    sia = SentimentIntensityAnalyzer()
    
    pos_counts = []
    sentiments = []
    for answer in df['processed_user_answer']:
        # Sentiment Analysis
        sentiment_score = sia.polarity_scores(answer)
        sentiments.append(sentiment_score)
        
        # Part-of-Speech (POS) Tagging for linguistic features
        tokens = word_tokenize(answer)
        tags = pos_tag(tokens, lang='eng') # Explicitly use the English tagger
        counts = {'NN': 0, 'VB': 0, 'JJ': 0, 'RB': 0} # Nouns, Verbs, Adjectives, Adverbs
        for _, tag in tags:
            if tag.startswith('NN'): counts['NN'] += 1
            elif tag.startswith('VB'): counts['VB'] += 1
            elif tag.startswith('JJ'): counts['JJ'] += 1
            elif tag.startswith('RB'): counts['RB'] += 1
        pos_counts.append(counts)

    sentiment_df = pd.DataFrame(sentiments)
    pos_df = pd.DataFrame(pos_counts)
    
    df = pd.concat([df, sentiment_df.rename(columns={'compound': 'sentiment_score'}), pos_df], axis=1)
    print("✅ Feature engineering complete.")

    # --- 3. Model Training ---
    print("\n--- Step 3: Training CatBoost Model ---")
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['Answer Type'])
    
    # Use all engineered features
    feature_columns = ['similarity_score', 'jaccard_score', 'word_count', 'sentiment_score', 'NN', 'VB', 'JJ', 'RB']
    X = df[feature_columns]

    classifier = CatBoostClassifier(iterations=100, verbose=0)
    classifier.fit(X, y)
    print("✅ Model training complete.")

    # --- 4. SHAP Analysis (The paper's core methodology) ---
    print("\n--- Step 4: Performing SHAP Analysis ---")
    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(X)
    
    # For multi-class, we take the mean absolute SHAP value across all classes
    mean_abs_shap = np.abs(shap_values).mean(axis=(0,1))
    
    feature_importance = pd.DataFrame(list(zip(X.columns, mean_abs_shap)), columns=['feature', 'importance'])
    feature_importance = feature_importance.sort_values('importance', ascending=False)
    
    print("✅ SHAP analysis complete.")
    print("\n--- Global Feature Importances (from most to least important) ---")
    print(feature_importance)

    # --- 5. Generate and Save Output Plot ---
    print("\n--- Step 5: Generating Output Plot ---")
    plt.figure(figsize=(10, 6))
    plt.barh(feature_importance['feature'], feature_importance['importance'], color='skyblue')
    plt.xlabel('Average SHAP Value (Impact on Model Output)')
    plt.title('Global Feature Importance for Answer Evaluation')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance_plot.png')
    print("✅ Plot saved to 'feature_importance_plot.png'.")

if __name__ == "__main__":
    analyze_feature_importance()
