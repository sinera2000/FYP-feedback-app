# migrate_to_mongo.py
# A one-time script to upload the QA dataset from CSV to MongoDB Atlas.

import pandas as pd
from pymongo import MongoClient
import os
from dotenv import load_dotenv

# --- IMPORTANT: SETUP YOUR .env FILE FIRST ---
# Create a .env file in your project directory and add your MongoDB connection string:
# MONGO_CONNECTION_STRING="mongodb+srv://<user>:<password>@<cluster-url>/?retryWrites=true&w=majority"

load_dotenv()

# --- Configuration ---
MONGO_URI = os.getenv("MONGO_CONNECTION_STRING")
if not MONGO_URI:
    raise Exception("MONGO_CONNECTION_STRING not found in .env file. Please add it.")

DB_NAME = "InterviewBotDB"
COLLECTION_NAME = "questions"
CSV_FILE_PATH = "final_production_dataset.csv" # Make sure this is your new, large dataset file

def migrate_data():
    """Connects to MongoDB, reads the CSV, and inserts the data."""
    print("--- 🚀 Starting Data Migration to MongoDB ---")

    try:
        # 1. Connect to MongoDB Atlas
        print(f"⏳ Connecting to MongoDB Atlas...")
        client = MongoClient(MONGO_URI)
        db = client[DB_NAME]
        collection = db[COLLECTION_NAME]
        print("✅ Successfully connected to MongoDB.")

        # 2. Read the CSV file
        print(f"⏳ Reading data from '{CSV_FILE_PATH}'...")
        try:
            # Use the correct column name for the label
            df = pd.read_csv(CSV_FILE_PATH)
            if 'Label' in df.columns and 'Answer Type' not in df.columns:
                df.rename(columns={'Label': 'Answer Type'}, inplace=True)
        except FileNotFoundError:
            print(f"❌ Error: The file '{CSV_FILE_PATH}' was not found.")
            return
        print(f"✅ Read {len(df)} rows from the CSV file.")

        # 3. Prepare data for insertion
        # Convert DataFrame to a list of dictionaries (BSON format for MongoDB)
        data_to_insert = df.to_dict(orient='records')

        # 4. Insert data into the collection
        print(f"⏳ Inserting {len(data_to_insert)} documents into the '{COLLECTION_NAME}' collection...")
        
        # Optional: Clear existing data to avoid duplicates on re-runs
        collection.delete_many({})
        print("🗑️ Cleared existing documents in the collection.")

        collection.insert_many(data_to_insert)
        print(f"✅ Successfully inserted {collection.count_documents({})} documents.")

    except Exception as e:
        print(f"❌ An error occurred during migration: {e}")
    finally:
        if 'client' in locals():
            client.close()
            print("🚪 MongoDB connection closed.")
            
    print("--- 🎉 Migration Complete! ---")

if __name__ == "__main__":
    migrate_data()
