# train.py
# This script trains the core evaluation model using data from MongoDB.
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sentence_transformers import SentenceTransformer, util
from catboost import CatBoostClassifier
import nltk
import joblib
import re
import os
from dotenv import load_dotenv
from pymongo import MongoClient


# --- Setup ---
print("--- Preparing for Training ---")
load_dotenv()
nltk.download('stopwords', quiet=True)

# --- MongoDB Configuration ---
MONGO_URI = os.getenv("MONGO_CONNECTION_STRING")
if not MONGO_URI:
    raise Exception("MONGO_CONNECTION_STRING not found in .env file.")
DB_NAME = "InterviewBotDB"
COLLECTION_NAME = "questions"

# --- Part 1: Load Data and Train the Core Model ---
print("\n--- Training the Core Evaluation Model ---")
try:
    print("⏳ Connecting to MongoDB to fetch training data...")
    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]
    collection = db[COLLECTION_NAME]
    
    # Fetch all documents from the collection
    cursor = collection.find({})
    df = pd.DataFrame(list(cursor))
    client.close()
    
    # Drop the MongoDB internal '_id' column
    if '_id' in df.columns:
        df.drop('_id', axis=1, inplace=True)

    print(f"✅ Successfully loaded {len(df)} rows from MongoDB.")
except Exception as e:
    print(f"❌ Error fetching data from MongoDB: {e}")
    raise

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

print("⏳ Loading S-BERT model and generating features... (This may take a moment)")
sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
ideal_embeddings = sbert_model.encode(df['processed_ideal_answer'].tolist(), show_progress_bar=True)
user_embeddings = sbert_model.encode(df['processed_user_answer'].tolist(), show_progress_bar=True)

print("⏳ Engineering features...")
df['similarity_score'] = util.cos_sim(ideal_embeddings, user_embeddings).diag().numpy()
df['jaccard_score'] = df.apply(lambda row: jaccard_similarity(row['processed_user_answer'], row['processed_ideal_answer']), axis=1)
df['word_count_diff'] = df['processed_user_answer'].apply(lambda x: len(x.split())) - df['processed_ideal_answer'].apply(lambda x: len(x.split()))
print("✅ Feature engineering complete.")

print("⏳ Training the CatBoost classifier...")
label_encoder = LabelEncoder()
df['answer_type_encoded'] = label_encoder.fit_transform(df['Answer Type'])

X = df[['similarity_score', 'jaccard_score', 'word_count_diff']]
y = df['answer_type_encoded']

classifier = CatBoostClassifier(
    iterations=500,
    learning_rate=0.05,
    depth=3,
    loss_function='MultiClass',
    verbose=0
)
classifier.fit(X, y)
print("✅ Core CatBoost model training complete.")

# --- Part 2: Save the Trained Models ---
print("\n--- Saving Model Artifacts ---")
classifier.save_model("catboost_classifier.cbm")
print("✅ CatBoost model saved to 'catboost_classifier.cbm'")
joblib.dump(label_encoder, 'label_encoder.pkl')
print("✅ LabelEncoder saved to 'label_encoder.pkl'")
print("\n🎉 Training complete! You can now run the app.")
