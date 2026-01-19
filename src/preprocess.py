import json
import pandas as pd
import os
from pathlib import Path

# Configuration
RAW_DATA_PATH = "data/raw/dataset.csv"  # or .json
PROCESSED_DATA_PATH = "data/processed/train.jsonl"
SYSTEM_PROMPT = "You are a specialized assistant trained to help with [Insert Task]."

def format_gemma_3(instruction, response):
    """Formats a single Q&A pair into the Gemma 3 control token structure."""
    # Prepend system prompt to the user instruction if applicable
    user_content = f"{SYSTEM_PROMPT}\n\n{instruction}"
    
    formatted_text = (
        f"<start_of_turn>user\n{user_content}<end_of_turn>\n"
        f"<start_of_turn>model\n{response}<end_of_turn>"
    )
    return formatted_text

def main():
    # Ensure directories exist
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    
    print(f"Loading data from {RAW_DATA_PATH}...")
    
    # Load data (Example for CSV)
    if RAW_DATA_PATH.endswith('.csv'):
        df = pd.read_csv(RAW_DATA_PATH)
    else:
        with open(RAW_DATA_PATH, 'r') as f:
            data = json.load(f)
        df = pd.DataFrame(data)

    # Apply formatting
    # Assumes columns are named 'question' and 'answer'
    print("Formatting data for Gemma 3...")
    df['text'] = df.apply(lambda row: format_gemma_3(row['question'], row['answer']), axis=1)

    # Save to JSONL for SFTTrainer
    df[['text']].to_json(PROCESSED_DATA_PATH, orient='records', lines=True)
    print(f"Successfully saved {len(df)} samples to {PROCESSED_DATA_PATH}")

if __name__ == "__main__":
    main()