import pandas as pd
import random

# --- Configuration ---
# This is the name of your full data file.
INPUT_FILE = 'evaluation_outputs.csv' 
# This is the name of the final blind file that will be created.
OUTPUT_FILE = 'evaluation_blind.csv'

def create_blind_evaluation_file(input_path, output_path):
    """
    Reads the full evaluation output file, anonymizes the feedback column headers,
    and shuffles the feedback content for each row to create the final blind version.
    """
    try:
        df = pd.read_csv(input_path)
        print(f"✅ Successfully read {len(df)} rows from '{input_path}'.")
    except FileNotFoundError:
        print(f"❌ Error: The input file '{input_path}' was not found. Please make sure it's in the same directory.")
        return

    # A list to store the processed data for the new blind file
    blind_data = []
    
    # The names of the original feedback columns to be processed
    feedback_columns = [
        'Approach_1_Feedback',
        'Approach_1_Enhanced_Feedback',
        'Approach_2_Feedback',
        'Approach_3_Feedback'
    ]
    
    # The new anonymous column names for the output file
    anonymous_columns = ['Feedback_A', 'Feedback_B', 'Feedback_C', 'Feedback_D']

    # Identify all other columns to keep in the final file
    columns_to_keep = [col for col in df.columns if col not in feedback_columns]

    # Loop through each row of the original dataframe
    for index, row in df.iterrows():
        # Create a dictionary for the new row, copying over the essential data
        new_row = {col: row[col] for col in columns_to_keep}
        
        # Get the feedback from the four original columns into a list
        feedback_list = [row[col] for col in feedback_columns]
        
        # --- Crucial step: Shuffle the feedback randomly for each row ---
        random.shuffle(feedback_list)
        
        # Add the shuffled feedback to the new row with anonymous keys
        for i, col_name in enumerate(anonymous_columns):
            new_row[col_name] = feedback_list[i]
            
        blind_data.append(new_row)

    # Convert the list of dictionaries to a new DataFrame
    blind_df = pd.DataFrame(blind_data)
    
    # Save the new DataFrame to a CSV file
    blind_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"✅ Successfully created '{output_path}' with {len(blind_df)} shuffled and anonymized rows.")

if __name__ == '__main__':
    create_blind_evaluation_file(INPUT_FILE, OUTPUT_FILE)