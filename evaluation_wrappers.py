# evaluation_wrappers.py
#
# This script contains the wrapper functions for generating feedback
# using the four different methodologies developed in the research.
# It uses the final, optimized logic and prompts from the main application.

import re
import numpy as np
import shap
import json
import random
import torch
from sentence_transformers import util
from groq import Groq

# --- CORE HELPER FUNCTIONS (Adapted from app_full.py) ---
# These functions are the building blocks used by the different approaches.

def preprocess_text(text):
    """Normalizes text by lowercasing and removing punctuation."""
    if not isinstance(text, str):
        text = str(text)
    return re.sub(r'[^\w\s]', '', text.lower())

def jaccard_similarity(text1, text2):
    """Calculates the Jaccard similarity between two texts."""
    set1 = set(text1.split())
    set2 = set(text2.split())
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union != 0 else 0

def get_missing_keywords(user_answer, ideal_answer, stop_words):
    """Finds keywords present in the ideal answer but missing from the user's answer."""
    ideal_keywords = set(re.findall(r'\w+', ideal_answer.lower())) - stop_words
    user_keywords = set(re.findall(r'\w+', user_answer.lower())) - stop_words
    missing = ideal_keywords - user_keywords
    return sorted([word for word in missing if len(word) > 2])

def get_shap_explanation(user_answer, ideal_answer, sbert_model, classifier, label_encoder, mode='positive'):
    """
    Generates SHAP explanations.
    mode='positive': returns words contributing to the predicted class.
    mode='negative': returns words contributing to the 'incorrect' class.
    """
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

    explainer = shap.Explainer(predictor, shap.maskers.Text(r"\W+"))
    shap_values = explainer([user_answer])

    if mode == 'positive':
        predicted_class_index = np.argmax(shap_values.values[0].sum(axis=0))
        words = [word for i, word in enumerate(shap_values.data[0]) if shap_values.values[0][i][predicted_class_index] > 0]
    else: # negative
        try:
            incorrect_class_index = list(label_encoder.classes_).index('incorrect')
            words = [word for i, word in enumerate(shap_values.data[0]) if shap_values.values[0][i][incorrect_class_index] > 0]
        except ValueError:
            return []
    return words

# --- LLM INTERACTION FUNCTIONS (Adapted from app_full.py with final prompts) ---

def summarize_strengths_with_groq(user_answer, positive_keywords, client_groq, llm_model):
    if not positive_keywords: return None
    positive_str = ", ".join(positive_keywords)
    prompt = f"""
    Based on the user's answer and a list of positive keywords identified by an AI, write a single, encouraging, human-readable sentence summarizing what the user did well.
    User Answer: "{user_answer}"
    Positive Keywords: [{positive_str}]
    Example Output: "Your answer was strong when you correctly mentioned concepts like reusability and type safety."
    """
    try:
        chat_completion = client_groq.chat.completions.create(messages=[{"role": "user", "content": prompt}], model=llm_model)
        return chat_completion.choices[0].message.content.strip()
    except Exception:
        return f"Your answer was strong when you mentioned: {', '.join(positive_keywords)}"

def get_logical_pairs_with_groq(user_answer, negative_keywords, missing_keywords, client_groq, llm_model):
    if not negative_keywords or not missing_keywords: return []
    negative_str = ", ".join(negative_keywords)
    missing_str = ", ".join(missing_keywords)
    prompt = f"""
    Analyze the user's answer, a list of negative keywords from their answer, and a list of missing keywords from the ideal answer.
    User Answer: "{user_answer}"
    Negative Keywords: [{negative_str}]
    Missing Keywords: [{missing_str}]
    Your task is to find up to 2 of the most logical pairs where a missing keyword is a direct conceptual replacement for a negative keyword. Only create a pair if it makes strong logical sense for improving the answer.
    Return the result as a JSON object with a single key "pairs" which contains a list of objects. If no logical pairs are found, return an empty list.
    Example: {{"pairs": [{{"term_to_replace": "word1", "suggestion_term": "word2"}}]}}
    """
    try:
        chat_completion = client_groq.chat.completions.create(messages=[{"role": "user", "content": prompt}], model=llm_model, temperature=0.2, response_format={"type": "json_object"})
        response_json = json.loads(chat_completion.choices[0].message.content)
        return response_json.get("pairs", [])
    except Exception:
        return []

def explain_missing_concepts_with_groq(ideal_answer, missing_keywords, client_groq, llm_model):
    if not missing_keywords: return None
    missing_str = ", ".join(missing_keywords)
    prompt = f"""
    A user's answer was missing the following key concepts: [{missing_str}].
    Based on the ideal answer provided below, write a short, helpful explanation (2-3 sentences) for a student, explaining why these concepts are important for a complete answer. Do not just list the keywords; explain their role.
    Ideal Answer: "{ideal_answer}"
    """
    try:
        chat_completion = client_groq.chat.completions.create(messages=[{"role": "user", "content": prompt}], model=llm_model)
        return chat_completion.choices[0].message.content.strip()
    except Exception:
        return f"Your answer could be more complete by including key ideas like: **{', '.join(missing_keywords[:5])}**."

# --- APPROACH 1: Rule-Based Counterfactual (Arbitrary Pairing) ---

def generate_feedback_approach1(evaluation, user_answer, ideal_answer, sbert_model, classifier, label_encoder, stop_words):
    if evaluation == 'Correct': return "✅ Excellent! Your answer was comprehensive and accurate."
    
    negative_keywords_raw = get_shap_explanation(user_answer, ideal_answer, sbert_model, classifier, label_encoder, mode='negative')
    negative_keywords = [w for w in negative_keywords_raw if w.lower() not in stop_words and len(w) > 2]
    missing_keywords = get_missing_keywords(user_answer, ideal_answer, stop_words)

    if not negative_keywords or not missing_keywords:
        return f"❌ **To improve:** Your answer could be more complete by including key ideas like: **{', '.join(missing_keywords[:5])}**."

    term_to_replace = random.choice(negative_keywords)
    suggestion_term = random.choice(missing_keywords)
    
    sentences = re.split(r'(?<=[.!?])\s+', user_answer)
    for sentence in sentences:
        if re.search(r'\b' + re.escape(term_to_replace) + r'\b', sentence, re.IGNORECASE):
            highlighted = re.sub(r'(\b' + re.escape(term_to_replace) + r'\b)', r'**\1**', sentence, flags=re.IGNORECASE)
            return f"💡 **Suggestion for Improvement:** For instance, in your sentence \"{highlighted}\", consider replacing '**{term_to_replace}**' with a concept like '**{suggestion_term}**'."
    
    return f"❌ **To improve:** Your answer could be more complete by including ideas like: **{', '.join(missing_keywords[:5])}**."

# --- APPROACH 1 ENHANCED: Semantic Counterfactual ---

def generate_feedback_approach1_enhanced(evaluation, user_answer, ideal_answer, sbert_model, classifier, label_encoder, stop_words):
    if evaluation == 'Correct': return "✅ Excellent! Your answer was comprehensive and accurate."

    negative_keywords_raw = get_shap_explanation(user_answer, ideal_answer, sbert_model, classifier, label_encoder, mode='negative')
    negative_keywords = [w for w in negative_keywords_raw if w.lower() not in stop_words and len(w) > 2]
    missing_keywords = get_missing_keywords(user_answer, ideal_answer, stop_words)

    if not negative_keywords or not missing_keywords:
        return f"❌ **To improve:** Your answer could be more complete by including key ideas like: **{', '.join(missing_keywords[:5])}**."
    
    try:
        term_to_replace = negative_keywords[0]
        negative_embedding = sbert_model.encode(term_to_replace)
        missing_embeddings = sbert_model.encode(missing_keywords)
        
        similarities = util.cos_sim(negative_embedding, missing_embeddings)
        best_match_index = torch.argmax(similarities)
        suggestion_term = missing_keywords[best_match_index.item()]
        
        sentences = re.split(r'(?<=[.!?])\s+', user_answer)
        for sentence in sentences:
            if re.search(r'\b' + re.escape(term_to_replace) + r'\b', sentence, re.IGNORECASE):
                highlighted = re.sub(r'(\b' + re.escape(term_to_replace) + r'\b)', r'**\1**', sentence, flags=re.IGNORECASE)
                return f"💡 **Suggestion for Improvement:** For instance, in your sentence \"{highlighted}\", a more precise concept to use instead of '**{term_to_replace}**' would be '**{suggestion_term}**'."
    except Exception:
        pass
        
    return f"❌ **To improve:** Your answer could be more complete by including ideas like: **{', '.join(missing_keywords[:5])}**."

# --- APPROACH 2: LLM Keyword Summary ---

def generate_feedback_approach2(evaluation, user_answer, ideal_answer, sbert_model, classifier, label_encoder, stop_words, client_groq, llm_model):
    if evaluation == 'Correct': return "✅ Excellent! Your answer was comprehensive and accurate."
    
    feedback = ""
    if evaluation == 'Partially Correct':
        feedback += "This is a good answer that is on the right track.\n\n"
        positive_keywords_raw = get_shap_explanation(user_answer, ideal_answer, sbert_model, classifier, label_encoder, mode='positive')
        positive_keywords = [w for w in positive_keywords_raw if w.lower() not in stop_words and len(w) > 2]
        strengths_summary = summarize_strengths_with_groq(user_answer, positive_keywords, client_groq, llm_model)
        if strengths_summary:
            feedback += f"✅ **What you did well:** {strengths_summary}\n\n"

    missing_keywords = get_missing_keywords(user_answer, ideal_answer, stop_words)
    if missing_keywords:
         feedback += f"❌ **To improve:** Your answer could be more complete by including key ideas like: **{', '.join(missing_keywords[:5])}**."

    return feedback.strip()

# --- APPROACH 3: Final Hybrid XAI-LLM Model (from app_full.py) ---

def generate_feedback_approach3(evaluation, user_answer, ideal_answer, sbert_model, classifier, label_encoder, stop_words, client_groq, llm_model):
    if evaluation == 'Correct':
        return "✅ Excellent! Your answer was comprehensive and accurate."

    feedback = ""
    # Strengths for Partially Correct
    if evaluation == 'Partially Correct':
        feedback += "This is a good answer that is on the right track.\n\n"
        positive_keywords_raw = get_shap_explanation(user_answer, ideal_answer, sbert_model, classifier, label_encoder, mode='positive')
        positive_keywords = [w for w in positive_keywords_raw if w.lower() not in stop_words and len(w) > 2]
        strengths_summary = summarize_strengths_with_groq(user_answer, positive_keywords, client_groq, llm_model)
        if strengths_summary:
            feedback += f"✅ **What you did well:** {strengths_summary}\n\n"
    else: # Incorrect
        feedback += "It seems your answer missed the key concepts for this question.\n\n"

    # Improvements for Partially Correct and Incorrect
    improvement_feedback = ""
    negative_keywords_raw = get_shap_explanation(user_answer, ideal_answer, sbert_model, classifier, label_encoder, mode='negative')
    negative_keywords = [w for w in negative_keywords_raw if w.lower() not in stop_words and len(w) > 2]
    missing_keywords = get_missing_keywords(user_answer, ideal_answer, stop_words)

    # 1. Try for Logical Counterfactuals
    logical_pairs = get_logical_pairs_with_groq(user_answer, negative_keywords, missing_keywords, client_groq, llm_model)
    if logical_pairs:
        suggestions = []
        sentences = re.split(r'(?<=[.!?])\s+', user_answer)
        used_sentences = set()
        for pair in logical_pairs:
            term_to_replace, suggestion_term = pair.get("term_to_replace"), pair.get("suggestion_term")
            if not term_to_replace or not suggestion_term: continue
            for sentence in sentences:
                if sentence not in used_sentences and re.search(r'\b' + re.escape(term_to_replace) + r'\b', sentence, re.IGNORECASE):
                    highlighted = re.sub(r'(\b' + re.escape(term_to_replace) + r'\b)', r'**\1**', sentence, flags=re.IGNORECASE)
                    suggestions.append(f"In your sentence \"{highlighted}\", a more precise concept to use instead of '**{term_to_replace}**' would be '**{suggestion_term}**'.")
                    used_sentences.add(sentence)
                    break
        if suggestions:
            improvement_feedback += "💡 **Specific Suggestions:**\n" + "\n".join(suggestions)
    
    # 2. Fallback to Conceptual Explanation
    if not improvement_feedback and missing_keywords:
        missing_concepts_explanation = explain_missing_concepts_with_groq(ideal_answer, missing_keywords, client_groq, llm_model)
        if missing_concepts_explanation:
            improvement_feedback += f"🧠 **Key Concepts to Review:**\n{missing_concepts_explanation}"

    return (feedback + improvement_feedback).strip()