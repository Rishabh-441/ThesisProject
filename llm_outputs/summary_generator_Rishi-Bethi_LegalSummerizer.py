import pandas as pd
import ast
import csv
from textsum.summarize import Summarizer

# 1. Initialize Summarizer with your specific legal model
# 'token_batch_length' should be adjusted based on your VRAM (8192-16384 is usually safe)
summarizer = Summarizer(
    model_name_or_path="Rishi-Bethi/LegalSummerizer",
    token_batch_length=1024  # Standard for most BART/T5-based legal models
)

# 2. Setup Paths
input_path = "/home/rishabh/ThesisProject/DataCreation/merged_processed_output.csv"
output_file = "generated_data/legalSummerizer_rishibethi_summary.csv"

# Load data - limiting to 2000 rows as per your requirement
df = pd.read_csv(input_path).head(2000)
column_name = "document"

# 3. Initialize the CSV file with a header
with open(output_file, mode='w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(["original_index", "generated_summary"]) 

print(f"⚖️ Processing {len(df)} legal documents with incremental saving...")

# 4. Processing Loop
for index, row in df.iterrows():
    raw_value = row[column_name]
    
    try:
        # Convert string-represented list back to a string
        # Using ast.literal_eval if your CSV stored it as ["word1", "word2"]
        actual_list = ast.literal_eval(raw_value)
        full_text = " ".join(actual_list)
        
        # Summarize
        print(f"Summarizing Row {index + 1}/{len(df)}...")
        summary = summarizer.summarize_string(full_text)
        
        # Immediate Save (Atomic writing)
        with open(output_file, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([index, summary])
            
    except Exception as e:
        print(f"⚠️ Error at row {index}: {e}")
        with open(output_file, mode='a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([index, f"Error: {str(e)}"])

print(f"✅ Process complete! Summaries saved to: {output_file}")