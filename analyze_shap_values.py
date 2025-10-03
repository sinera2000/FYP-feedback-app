# analyze_shap_values.py
# This script demonstrates and visualizes the output of the "app_shap_only.py"
# methodology for a sample user answer.

import pandas as pd
import numpy as np
import re
import shap
from sentence_transformers import SentenceTransformer, util
from catboost import CatBoostClassifier
import joblib
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords

# --- 1. INITIAL SETUP & MODEL LOADING ---
print("--- ⏳ Initializing & Loading Models ---")
try:
    # Download stopwords if not already present
    nltk.download('stopwords', quiet=True)
    stop_words = set(stopwords.words('english'))
    
    sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
    classifier = CatBoostClassifier()
    classifier.load_model("catboost_classifier.cbm")
    label_encoder = joblib.load('label_encoder.pkl')
    print("✅ All models loaded.")
except FileNotFoundError as e:
    print(f"❌ Model/Data loading error: {e}. Ensure all files are present and you've run train.py.")
    exit()

# --- 2. SAMPLE DATA ---
# We'll use a representative "partially correct" answer for this analysis.
# This simulates a real scenario from your application.
user_answer = "Inheritance in Java is when a class inherits properties and methods from another class. So you have a parent class, or I think it's called the superclass, and a child class, which can reuse the code."
ideal_answer = "Inheritance in Java is a mechanism in which one object acquires all the properties and behaviors of a parent object. It is an important part of OOPs (Object Oriented programming system). The idea behind inheritance in Java is that you can create new classes that are built upon existing classes. When you inherit from an existing class, you can reuse methods and fields of the parent class."

# --- 3. EVALUATION & SHAP ANALYSIS FUNCTIONS (from app_shap_only.py) ---
def preprocess_text(text):
    if not isinstance(text, str): text = str(text)
    return re.sub(r'[^\w\s]', '', text.lower())

def jaccard_similarity(text1, text2):
    set1 = set(text1.split())
    set2 = set(text2.split())
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union != 0 else 0

# --- 4. PERFORM THE ANALYSIS ---
print("\n--- 🔬 Performing SHAP Analysis on Sample Answer ---")

# The predictor function must create all features the model was trained on
def predictor(texts):
    processed_texts = [preprocess_text(t) for t in texts]
    processed_ideal = preprocess_text(ideal_answer)
    text_embeddings = sbert_model.encode(processed_texts)
    ideal_embedding = sbert_model.encode(processed_ideal)
    features = []
    for i in range(len(processed_texts)):
        sim_score = util.cos_sim(text_embeddings[i], ideal_embedding).item()
        jaccard = jaccard_similarity(processed_texts[i], processed_ideal)
        word_diff = len(processed_texts[i].split()) - len(processed_ideal.split())
        features.append([sim_score, jaccard, word_diff])
    return classifier.predict_proba(np.array(features))

# Run the evaluation to find the predicted class
features = [[
    util.cos_sim(sbert_model.encode(preprocess_text(user_answer)), sbert_model.encode(preprocess_text(ideal_answer))).item(),
    jaccard_similarity(preprocess_text(user_answer), preprocess_text(ideal_answer)),
    len(preprocess_text(user_answer).split()) - len(preprocess_text(ideal_answer).split())
]]
prediction_index = classifier.predict(features)[0][0]
predicted_class = label_encoder.inverse_transform([prediction_index])[0]
print(f"✅ Model classified the sample answer as: '{predicted_class}'")

# Create the SHAP explainer and get the values
explainer = shap.Explainer(predictor, shap.maskers.Text())
shap_values = explainer([user_answer])

# --- 5. INTERPRET AND VISUALIZE THE RESULTS ---
print("\n--- 📊 Interpreting SHAP Values ---")

# Get the index for the predicted class
predicted_class_index = list(label_encoder.classes_).index(predicted_class)

# Separate positive and negative keywords based on their contribution to the PREDICTED class
words = shap_values.data[0]
s_values_for_class = shap_values.values[0][:, predicted_class_index]

# --- FIX: Filter the raw keywords to remove noise ---
positive_raw = [words[i] for i, v in enumerate(s_values_for_class) if v > 0]
negative_raw = [words[i] for i, v in enumerate(s_values_for_class) if v < 0]

positive_keywords = [word for word in positive_raw if word.lower() not in stop_words and len(word) > 1]
negative_keywords = [word for word in negative_raw if word.lower() not in stop_words and len(word) > 1]


print("\n--- Textual Interpretation ---")
print(f"The model's prediction of '{predicted_class}' was influenced by the following factors:")
print(f"✅ Positive Contributors (words pushing the score towards '{predicted_class}'):")
print(f"   - {', '.join(positive_keywords)}")
print(f"❌ Negative Contributors (words pushing the score away from '{predicted_class}'):")
print(f"   - {', '.join(negative_keywords)}")


# Generate and save the force plot
print("\n--- Visual Interpretation ---")
try:
    # --- FIX: Use the more reliable `shap_values.base_values` attribute for plotting ---
    # The base_values attribute of the Explanation object is more reliable for multi-class outputs.
    base_value = shap_values.base_values[0][predicted_class_index]

    # Create the force plot
    force_plot = shap.force_plot(
        base_value,
        shap_values.values[0][:, predicted_class_index],
        shap_values.data[0],
        matplotlib=True,
        show=False
    )
    plt.title(f"SHAP Force Plot for '{predicted_class.title()}' Prediction")
    plt.savefig("shap_force_plot.png", bbox_inches='tight')
    plt.close()
    print("✅ SHAP force plot has been saved as 'shap_force_plot.png'.")
except Exception as e:
    print(f"❌ Could not generate plot. Error: {e}")

print("\n--- 🎉 Analysis Complete! ---")
