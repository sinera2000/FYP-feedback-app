# visualize_accuracy_curves.py
# This script evaluates the CatBoost classifier and visualizes its performance
# using multi-class ROC curves.

import pandas as pd
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc
from sentence_transformers import SentenceTransformer, util
from catboost import CatBoostClassifier
import re
import os
from dotenv import load_dotenv
from pymongo import MongoClient
import matplotlib.pyplot as plt
from itertools import cycle

# --- Setup ---
print("--- Preparing for Model Evaluation and Visualization ---")
load_dotenv()

# --- MongoDB Configuration ---
MONGO_URI = os.getenv("MONGO_CONNECTION_STRING")
if not MONGO_URI:
    raise Exception("MONGO_CONNECTION_STRING not found in .env file.")
DB_NAME = "InterviewBotDB"
COLLECTION_NAME = "questions"

def visualize_roc_curves():
    """Loads data, trains a model, and plots the multi-class ROC curves."""
    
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

    # --- 2. Feature Engineering ---
    print("\n--- Step 2: Engineering Features ---")
    
    def preprocess_text(text):
        if not isinstance(text, str): text = str(text)
        return re.sub(r'[^\w\s]', '', text.lower())

    def jaccard_similarity(text1, text2):
        set1 = set(text1.split())
        set2 = set(text2.split())
        return len(set1.intersection(set2)) / len(set1.union(set2)) if len(set1.union(set2)) > 0 else 0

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
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"✅ Data split into {len(X_train)} training samples and {len(X_test)} testing samples.")

    classifier = CatBoostClassifier(iterations=500, learning_rate=0.05, depth=3, loss_function='MultiClass', verbose=0)
    classifier.fit(X_train, y_train)
    print("✅ Model training complete.")

    # --- 4. Generate ROC Curves ---
    print("\n--- Step 4: Generating ROC Curves for Visualization ---")
    
    # Get prediction probabilities for the test set
    y_score = classifier.predict_proba(X_test)
    
    # Binarize the true labels
    n_classes = len(label_encoder.classes_)
    y_test_binarized = label_binarize(y_test, classes=range(n_classes))

    # Compute ROC curve and ROC area for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_binarized[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Plot all ROC curves
    plt.figure(figsize=(10, 8))
    colors = cycle(['aqua', 'darkorange', 'cornflowerblue'])
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label='ROC curve of class {0} (area = {1:0.2f})'
                 ''.format(label_encoder.classes_[i], roc_auc[i]))

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Multi-Class Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc="lower right")
    
    # Save the plot
    plt.savefig('roc_curves.png')
    print("✅ ROC curve plot saved to 'roc_curves.png'.")
    print("\n--- 🎉 Visualization Complete! ---")

if __name__ == "__main__":
    visualize_roc_curves()
