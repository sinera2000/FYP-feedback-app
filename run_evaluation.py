# run_evaluation.py
#
# This script runs the comparative evaluation of the four feedback methodologies.
# It reads a sample CSV, generates feedback for each approach using the wrappers,
# and saves the results to a new CSV file.

import os
import pandas as pd
from dotenv import load_dotenv
from groq import Groq
import joblib
from sentence_transformers import SentenceTransformer
from catboost import CatBoostClassifier
import nltk
from nltk.corpus import stopwords

# --- Correctly import the updated wrapper functions ---
from evaluation_wrappers import (
    generate_feedback_approach1,
    generate_feedback_approach1_enhanced,
    generate_feedback_approach2,
    generate_feedback_approach3,
    preprocess_text,  # Also import helpers used for classification
    jaccard_similarity
)
from sentence_transformers import util
import numpy as np

# --- CONFIGURATION ---
INPUT_CSV = 'evaluation_sample.csv'
OUTPUT_CSV = 'evaluation_outputs.csv'
LLM_MODEL = "llama-3.1-8b-instant"

# --- MAIN EXECUTION ---

def run_classification(user_answer, ideal_answer, sbert_model, classifier, label_encoder):
    """Runs just the classification part to get the evaluation label."""
    processed_user = preprocess_text(user_answer)
    processed_ideal = preprocess_text(ideal_answer)
    
    user_embedding = sbert_model.encode(processed_user)
    ideal_embedding = sbert_model.encode(processed_ideal)
    
    sim_score = util.cos_sim(user_embedding, ideal_embedding).item()
    jaccard = jaccard_similarity(processed_user, processed_ideal)
    word_diff = len(processed_user.split()) - len(processed_ideal.split())
    
    features = [[sim_score, jaccard, word_diff]]
    prediction_index = classifier.predict(features)[0][0]
    evaluation_result = label_encoder.inverse_transform([prediction_index])[0]
    return evaluation_result.capitalize()

if __name__ == '__main__':
    print("--- ⏳ Starting Comparative Evaluation Generation ---")
    
    # 1. Load Environment and API Keys
    load_dotenv()
    try:
        api_key = os.getenv('GROQ_API_KEY')
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env file.")
        client_groq = Groq(api_key=api_key)
        print("✅ Groq client configured.")
    except Exception as e:
        print(f"❌ Groq API Key Error: {e}")
        exit()

    # 2. Load Models and Utilities
    try:
        print("--- ⏳ Loading ML Models... ---")
        nltk.download('stopwords', quiet=True)
        stop_words = set(stopwords.words('english'))
        sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
        classifier = CatBoostClassifier()
        classifier.load_model("catboost_classifier.cbm")
        label_encoder = joblib.load('label_encoder.pkl')
        print("✅ All ML models loaded.")
    except FileNotFoundError as e:
        print(f"❌ Model loading error: {e}. Make sure model files are in the same directory.")
        exit()

    # 3. Read Input Data
    try:
        df = pd.read_csv(INPUT_CSV)
        print(f"✅ Found {len(df)} samples in '{INPUT_CSV}'.")
    except FileNotFoundError:
        print(f"❌ Error: Input file '{INPUT_CSV}' not found.")
        exit()

    # 4. Process Each Row and Generate Feedback
    results = []
    for index, row in df.iterrows():
        print(f"--- ⚙️  Processing sample {index + 1}/{len(df)} ---")
        question = row['Question']
        user_answer = row['User_Answer']
        ideal_answer = row['Ideal_Answer']
        
        # Get the classification for the answer
        evaluation = run_classification(user_answer, ideal_answer, sbert_model, classifier, label_encoder)

        # Generate feedback from all four methodologies
        feedback_a1 = generate_feedback_approach1(
            evaluation, user_answer, ideal_answer, sbert_model, classifier, label_encoder, stop_words
        )
        feedback_a1e = generate_feedback_approach1_enhanced(
            evaluation, user_answer, ideal_answer, sbert_model, classifier, label_encoder, stop_words
        )
        feedback_a2 = generate_feedback_approach2(
            evaluation, user_answer, ideal_answer, sbert_model, classifier, label_encoder, stop_words, client_groq, LLM_MODEL
        )
        feedback_a3 = generate_feedback_approach3(
            evaluation, user_answer, ideal_answer, sbert_model, classifier, label_encoder, stop_words, client_groq, LLM_MODEL
        )

        results.append({
            'Question': question,
            'User_Answer': user_answer,
            'Ideal_Answer': ideal_answer,
            'Evaluation': evaluation,
            'Approach_1_Feedback': feedback_a1,
            'Approach_1_Enhanced_Feedback': feedback_a1e,
            'Approach_2_Feedback': feedback_a2,
            'Approach_3_Feedback': feedback_a3
        })

    # 5. Save Results to Output CSV
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
    
    print(f"\n--- ✅ Done! ---")
    print(f"Results for all {len(results_df)} samples have been saved to '{OUTPUT_CSV}'.")