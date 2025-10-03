# evaluate_model_extended.py
# This script evaluates the performance of the CatBoost classifier,
# including accuracy, a detailed report, and a confusion matrix.

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sentence_transformers import SentenceTransformer, util
from catboost import CatBoostClassifier
import re
import os
from dotenv import load_dotenv
from pymongo import MongoClient

# --- Setup ---
print("--- Preparing for Model Evaluation ---")
load_dotenv()

# --- MongoDB Configuration ---
MONGO_URI = os.getenv("MONGO_CONNECTION_STRING")
if not MONGO_URI:
    raise Exception("MONGO_CONNECTION_STRING not found in .env file.")
DB_NAME = "InterviewBotDB"
COLLECTION_NAME = "questions"

def evaluate_model():
    """Loads data, trains a model on a subset, and evaluates its performance."""
    
    # --- 1. Load Data from MongoDB ---
    print("\n--- Step 1: Loading Data ---")
    try:
        print("⏳ Connecting to MongoDB to fetch data...")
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

    # --- 2. Feature Engineering ---
    print("\n--- Step 2: Engineering Features ---")
    
    def preprocess_text(text):
        if not isinstance(text, str): text = str(text)
        text = re.sub(r'[^\w\s]', '', text.lower())
        return text

    def jaccard_similarity(text1, text2):
        set1 = set(text1.split())
        set2 = set(text2.split())
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        return intersection / union if union != 0 else 0

    df['processed_ideal_answer'] = df['Ideal Answer'].apply(preprocess_text)
    df['processed_user_answer'] = df['User Answer'].apply(preprocess_text)

    print("⏳ Loading S-BERT model... (This may take a moment)")
    sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
    ideal_embeddings = sbert_model.encode(df['processed_ideal_answer'].tolist(), show_progress_bar=True)
    user_embeddings = sbert_model.encode(df['processed_user_answer'].tolist(), show_progress_bar=True)

    df['similarity_score'] = util.cos_sim(ideal_embeddings, user_embeddings).diag().numpy()
    df['jaccard_score'] = df.apply(lambda row: jaccard_similarity(row['processed_user_answer'], row['processed_ideal_answer']), axis=1)
    df['word_count_diff'] = df['processed_user_answer'].apply(lambda x: len(x.split())) - df['processed_ideal_answer'].apply(lambda x: len(x.split()))
    print("✅ Feature engineering complete.")

    # --- 3. Data Splitting and Training ---
    print("\n--- Step 3: Splitting Data and Training Model ---")
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['Answer Type'])
    X = df[['similarity_score', 'jaccard_score', 'word_count_diff']]
    
    # Split the data: 80% for training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"✅ Data split into {len(X_train)} training samples and {len(X_test)} testing samples.")

    classifier = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=3,
        loss_function='MultiClass',
        verbose=0
    )
    classifier.fit(X_train, y_train)
    print("✅ Model training complete.")

    # --- 4. Evaluation ---
    print("\n--- Step 4: Evaluating Model Performance ---")
    y_pred = classifier.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=label_encoder.classes_)
    
    # Calculate and format the confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm,
                         index = label_encoder.classes_, 
                         columns = label_encoder.classes_)
    cm_df.index.name = 'Actual'
    cm_df.columns.name = 'Predicted'
    
    # --- Print everything ---
    print("\n" + "="*60)
    print(" " * 20 + "MODEL EVALUATION RESULTS")
    print("="*60)
    print(f"\nOverall Model Accuracy: {accuracy:.4f} ({accuracy:.2%})\n")
    
    print("-" * 60)
    print(" " * 22 + "Confusion Matrix")
    print("-" * 60)
    print(cm_df)
    print("\n" + "-" * 60)
    
    print("\nDetailed Classification Report:\n")
    print(report)
    print("="*60)

if __name__ == "__main__":
    evaluate_model()
