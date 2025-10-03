import pandas as pd
import random

# --- Configuration ---
INPUT_FILE = 'evaluation_outputs.csv'
OUTPUT_FILE = 'evaluation_blind_18_samples.csv'
SAMPLES_PER_CATEGORY = 6

def create_stratified_blind_sample(input_path, output_path, num_samples):
    """
    Creates a smaller, stratified, and blinded evaluation file from a larger one.
    """
    try:
        df = pd.read_csv(input_path)
        print(f"✅ Successfully read {len(df)} rows from '{input_path}'.")
    except FileNotFoundError:
        print(f"❌ Error: The input file '{input_path}' was not found. Please make sure it's in the same directory.")
        return

    # 1. Stratify the data by the 'Evaluation' column
    correct_df = df[df['Evaluation'] == 'Correct']
    partially_df = df[df['Evaluation'] == 'Partially Correct']
    incorrect_df = df[df['Evaluation'] == 'Incorrect']

    # Check if there are enough samples in each category
    if len(correct_df) < num_samples or len(partially_df) < num_samples or len(incorrect_df) < num_samples:
        print(f"❌ Error: Not enough samples to draw {num_samples} from each category.")
        print(f"   Found {len(correct_df)} 'Correct', {len(partially_df)} 'Partially Correct', and {len(incorrect_df)} 'Incorrect' samples.")
        return

    # 2. Take a random sample from each category
    correct_samples = correct_df.sample(n=num_samples, random_state=42) # random_state for reproducibility
    partially_samples = partially_df.sample(n=num_samples, random_state=42)
    incorrect_samples = incorrect_df.sample(n=num_samples, random_state=42)

    # 3. Combine the samples and shuffle the entire dataframe
    combined_df = pd.concat([correct_samples, partially_samples, incorrect_samples])
    stratified_sample_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"✅ Created a stratified sample of {len(stratified_sample_df)} rows.")

    # 4. Anonymize and shuffle the feedback for the new sample
    blind_data = []
    feedback_columns = [
        'Approach_1_Feedback',
        'Approach_1_Enhanced_Feedback',
        'Approach_2_Feedback',
        'Approach_3_Feedback'
    ]
    anonymous_columns = ['Feedback_A', 'Feedback_B', 'Feedback_C', 'Feedback_D']

    for index, row in stratified_sample_df.iterrows():
        new_row = {
            'Question': row['Question'],
            'User_Answer': row['User_Answer'],
            'Ideal_Answer': row['Ideal_Answer']
        }
        feedback_list = [row[col] for col in feedback_columns]
        random.shuffle(feedback_list)
        
        for i, col_name in enumerate(anonymous_columns):
            new_row[col_name] = feedback_list[i]
            
        blind_data.append(new_row)

    blind_df = pd.DataFrame(blind_data)
    blind_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    
    print(f"✅ Successfully created '{output_path}' with {len(blind_df)} stratified, shuffled, and anonymized rows.")

if __name__ == '__main__':
    create_stratified_blind_sample(INPUT_FILE, OUTPUT_FILE, SAMPLES_PER_CATEGORY)