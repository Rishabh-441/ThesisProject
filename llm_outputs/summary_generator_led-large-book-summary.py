import pandas as pd
import ast
import csv
import torch
from transformers import AutoTokenizer
from textsum.summarize import Summarizer

# 1. Initialize Tokenizer & Summarizer
model_name = "Rishi-Bethi/LegalSummerizer"
tokenizer = AutoTokenizer.from_pretrained(model_name)

summarizer = Summarizer(
    model_name_or_path=model_name,
    token_batch_length=16384  # Keeping your author-recommended length
)

# 2. Setup Data
input_path = "/home/rishabh/ThesisProject/DataCreation/merged_processed_output.csv"
output_file = "generated_data/legal_summaries_validated.csv"
df = pd.read_csv(input_path).head(2000)
column_name = "document"

with open(output_file, mode='w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(["generated_summary"]) 

print(f"Processing {len(df)} rows with validation...")

# 3. Processing Loop
for index, row in df.iterrows():
    try:
        raw_value = row[column_name]
        actual_list = ast.literal_eval(raw_value)
        full_text = " ".join(actual_list).strip()
        
        if not full_text:
            continue

        # --- VALIDATION STEP ---
        # We encode on the CPU first to check for "illegal" indices or lengths
        tokens = tokenizer(
            full_text, 
            truncation=True, 
            max_length=16384, 
            return_tensors="pt"
        )
        
        input_ids = tokens['input_ids']
        
        # Check 1: Is any token ID higher than the model's vocabulary?
        # This is the most common cause of the 'srcIndex' error
        if torch.any(input_ids >= tokenizer.vocab_size):
            print(f"Row {index}: Found Out-of-Vocab tokens. Cleaning...")
            # Decode and re-encode to strip illegal tokens
            full_text = tokenizer.decode(input_ids[0], skip_special_tokens=True)

        # 4. Summarize
        print(f"Summarizing Row {index + 1}...")
        summary = summarizer.summarize_string(full_text)
        
        with open(output_file, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([summary])
            
    except Exception as e:
        print(f"Error at row {index}: {e}")
        # If CUDA asserts, we must stop the script immediately
        if "device-side assert" in str(e):
            print("🛑 GPU Error: You must restart your Python/Jupyter kernel.")
            break

print("Process complete!")