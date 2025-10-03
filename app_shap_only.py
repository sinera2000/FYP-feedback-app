# app_shap_only.py
# This version implements "Counterfactual Explanations" as a novel feature.
import os
import pandas as pd
import numpy as np
import re
import shap
import json
import random # Imported for randomized suggestions
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util
from catboost import CatBoostClassifier
import nltk
from nltk.corpus import stopwords
import joblib
from flask import Flask, render_template, request, redirect, url_for, session

# --- 1. INITIAL SETUP & MODEL LOADING ---
print("--- ⏳ Initializing & Loading Models (Counterfactual Version) ---")
load_dotenv()

app = Flask(__name__)
app.secret_key = os.urandom(24)

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

try:
    sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
    classifier = CatBoostClassifier()
    classifier.load_model("catboost_classifier.cbm")
    label_encoder = joblib.load('label_encoder.pkl')
    df = pd.read_csv('Final_Dataset_Production_Ready.csv') # Assumes this is the new, larger dataset
    qa_pairs = df.set_index('Question')['Ideal Answer'].to_dict()
    print("✅ All local models and datasets loaded.")
except FileNotFoundError as e:
    print(f"❌ Model/Data loading error: {e}. Ensure all files are present and you've run train.py.")
    exit()

# --- 2. INTERVIEW BOT FUNCTIONS ---
def select_questions(num_questions=3):
    all_questions = list(qa_pairs.keys())
    np.random.shuffle(all_questions)
    return all_questions[:num_questions]

# --- 3. EVALUATION & FEEDBACK FUNCTIONS ---
def preprocess_text(text):
    if not isinstance(text, str): text = str(text)
    # Remove punctuation and convert to lower case
    text = re.sub(r'[^\w\s]', '', text.lower())
    return text

# Helper function for new features
def jaccard_similarity(text1, text2):
    set1 = set(text1.split())
    set2 = set(text2.split())
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union != 0 else 0

def get_positive_shap_explanation(user_answer, ideal_answer):
    """Gets a list of words that positively contributed to the evaluation."""
    # The predictor function must now create all features the model was trained on
    def predictor(texts):
        # Preprocess input texts
        processed_texts = [preprocess_text(t) for t in texts]
        processed_ideal = preprocess_text(ideal_answer)

        # Generate embeddings
        text_embeddings = sbert_model.encode(processed_texts)
        ideal_embedding = sbert_model.encode(processed_ideal)

        # Calculate features
        features = []
        for i in range(len(processed_texts)):
            sim_score = util.cos_sim(text_embeddings[i], ideal_embedding).item()
            jaccard = jaccard_similarity(processed_texts[i], processed_ideal)
            word_diff = len(processed_texts[i].split()) - len(processed_ideal.split())
            features.append([sim_score, jaccard, word_diff])

        return classifier.predict_proba(np.array(features))

    explainer = shap.Explainer(predictor, shap.maskers.Text())
    shap_values = explainer([user_answer])
    predicted_class_index = np.argmax(shap_values.values[0].sum(axis=0))
    return [word for i, word in enumerate(shap_values.data[0]) if shap_values.values[0][i][predicted_class_index] > 0]

def get_negative_shap_explanation(user_answer, ideal_answer):
    """Gets a list of words that contributed to an 'incorrect' evaluation."""
    # The predictor function must be updated here as well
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

    explainer = shap.Explainer(predictor, shap.maskers.Text())
    shap_values = explainer([user_answer])
    try:
        incorrect_class_index = list(label_encoder.classes_).index('incorrect')
        return [word for i, word in enumerate(shap_values.data[0]) if shap_values.values[0][i][incorrect_class_index] > 0]
    except ValueError:
        return []


def get_missing_keywords(user_answer, ideal_answer):
    ideal_keywords = set(re.findall(r'\w+', ideal_answer.lower())) - stop_words
    user_keywords = set(re.findall(r'\w+', user_answer.lower())) - stop_words
    return sorted(list(ideal_keywords - user_keywords))

def generate_counterfactual_suggestion(user_answer, negative_keywords, missing_keywords):
    """Creates a suggestion by finding a sentence with a negative keyword and proposing a replacement."""
    if not negative_keywords or not missing_keywords:
        return None

    # --- UPDATED: Use random choice for more varied suggestions ---
    term_to_replace = random.choice(negative_keywords)
    suggestion_term = random.choice(missing_keywords)

    sentences = re.split(r'(?<=[.!?])\s+', user_answer)
    offending_sentence = ""
    for sentence in sentences:
        if re.search(r'\b' + re.escape(term_to_replace) + r'\b', sentence, re.IGNORECASE):
            offending_sentence = sentence
            break

    if offending_sentence:
        highlighted_sentence = re.sub(r'(\b' + re.escape(term_to_replace) + r'\b)', r'**\1**', offending_sentence, flags=re.IGNORECASE)
        return f"For instance, consider this part of your answer: \"{highlighted_sentence}\". Replacing the term '**{term_to_replace}**' with a concept like '**{suggestion_term}**' could improve your answer's accuracy."
    return None

def generate_feedback(evaluation, positive_keywords, missing_keywords, counterfactual_suggestion=None):
    feedback = ""
    if evaluation == 'partially correct':
        feedback += "This is a good answer that is on the right track.\n"
        if positive_keywords:
            feedback += f"✅ **Positive Keywords:** Your answer was strong when you mentioned: **{', '.join(positive_keywords)}**.\n"
    elif evaluation == 'correct':
        feedback += "✅ Excellent! Your answer was comprehensive and accurate."
    else: # incorrect
        feedback += "It seems your answer missed the key concepts for this question.\n"

    if counterfactual_suggestion:
        feedback += f"\n💡 **Suggestion for Improvement:** {counterfactual_suggestion}\n"

    if missing_keywords and not counterfactual_suggestion:
        feedback += f"❌ **To improve:** Your answer could be more complete by including: **{', '.join(missing_keywords[:5])}**."

    return feedback

def run_evaluation(user_answer, ideal_answer):
    # Preprocess texts
    processed_user = preprocess_text(user_answer)
    processed_ideal = preprocess_text(ideal_answer)

    # Generate embeddings
    user_embedding = sbert_model.encode(processed_user)
    ideal_embedding = sbert_model.encode(processed_ideal)

    # --- UPDATED: Calculate all features for prediction ---
    sim_score = util.cos_sim(user_embedding, ideal_embedding).item()
    jaccard = jaccard_similarity(processed_user, processed_ideal)
    word_diff = len(processed_user.split()) - len(processed_ideal.split())

    # Create the feature vector in the same order as training
    features = [[sim_score, jaccard, word_diff]]

    print(f"DEBUG: Features = {features}")
    prediction_index = classifier.predict(features)[0][0]
    evaluation_result = label_encoder.inverse_transform([prediction_index])[0]

    score = 0
    if evaluation_result == 'correct': score = 2
    elif evaluation_result == 'partially correct': score = 1
    return {"evaluation": evaluation_result, "score": score}


# --- 4. FLASK WEB ROUTES ---
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        session['interview_data'] = {"questions": select_questions(), "answers": [], "current_q_index": 0}
        return redirect(url_for('interview'))
    return render_template('index.html', title="Start Interview")

@app.route('/interview', methods=['GET', 'POST'])
def interview():
    if 'interview_data' not in session: return redirect(url_for('index'))
    interview_data = session['interview_data']
    q_index = interview_data['current_q_index']
    questions = interview_data['questions']

    if request.method == 'POST':
        user_answer = request.form['user_answer']
        current_question = questions[q_index]
        ideal_answer = qa_pairs.get(current_question)
        evaluation = run_evaluation(user_answer, ideal_answer)
        interview_data['answers'].append({
            "question": current_question, "answer": user_answer,
            "evaluation": evaluation['evaluation'], "score": evaluation['score']
        })
        interview_data['current_q_index'] += 1
        session['interview_data'] = interview_data
        return redirect(url_for('interview'))

    if q_index >= len(questions): return redirect(url_for('feedback'))
    current_question = questions[q_index]
    return render_template('interview.html', question_number=q_index + 1, total_questions=len(questions), question=current_question)

@app.route('/feedback')
def feedback():
    if 'interview_data' not in session: return redirect(url_for('index'))
    results = session.get('interview_data', {}).get('answers', [])

    for result in results:
        ideal_answer = qa_pairs.get(result['question'])
        if ideal_answer:
            missing_keywords = get_missing_keywords(result['answer'], ideal_answer)
            positive_keywords = []
            counterfactual_suggestion = None

            if result['evaluation'] != 'correct':
                # For any non-perfect answer, try to generate a counterfactual
                negative_keywords = get_negative_shap_explanation(result['answer'], ideal_answer)
                counterfactual_suggestion = generate_counterfactual_suggestion(result['answer'], negative_keywords, missing_keywords)

            if result['evaluation'] == 'partially correct':
                positive_keywords = get_positive_shap_explanation(result['answer'], ideal_answer)

            result['detailed_feedback'] = generate_feedback(
                result['evaluation'],
                positive_keywords,
                missing_keywords,
                counterfactual_suggestion
            )

    total_score = sum(item['score'] for item in results)
    max_score = len(results) * 2
    final_percentage = (total_score / max_score) * 100 if max_score > 0 else 0

    session.pop('interview_data', None)
    return render_template('feedback.html', results=results,
                           total_score=total_score, max_score=max_score,
                           final_percentage=final_percentage)

if __name__ == '__main__':
    app.run(debug=True)