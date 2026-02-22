from rouge_score import rouge_scorer
import pandas as pd 
import ast
from tqdm import tqdm  # 1. Import tqdm

# --- CONFIGURATION ---
REF_PATH = '/home/rishabh/ThesisProject/DataCreation/merged_processed_output.csv'
CAND_PATH = '/home/rishabh/ThesisProject/llm_outputs/generated_data/legal_summaries_validated.csv'

def parse_and_join(text_data):
    """
    Parses a stringified list "['s1', 's2']" into a single string "s1 s2".
    """
    try:
        if pd.isna(text_data): return ""
        
        # Convert string "['...']" -> list ['...']
        actual_list = ast.literal_eval(text_data)
        
        # Join list elements into one string with a SPACE
        return ' '.join(actual_list)
        
    except (ValueError, SyntaxError):
        # Fallback if data is not a list (e.g. already a string)
        return str(text_data)

# --- LOAD DATA ---
print("Loading data...")
ref_df = pd.read_csv(REF_PATH)
cand_df = pd.read_csv(CAND_PATH)

# Determine the number of rows to process (based on the smaller file)
num_docs = min(len(ref_df), len(cand_df))
print(f"Loaded {len(ref_df)} references and {len(cand_df)} candidates.")
print(f"Processing first {num_docs} documents...\n")

# --- INITIALIZE SCORER ---
scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
results = []

# --- MAIN LOOP WITH TQDM ---
# 2. Wrap the range with tqdm for the progress bar
for i in tqdm(range(num_docs), desc="Calculating ROUGE"):
    
    # Get and clean the Reference (Ground Truth)
    # assuming ref_df['summary'] is the list-string "['s1', 's2']"
    reference_text = parse_and_join(ref_df['summary'][i])
    
    # Get and clean the Candidate (LLM Output)
    # usually this is just a string, but good to be safe
    candidate_summary = str(cand_df['generated_summary'][i]) if pd.notna(cand_df['generated_summary'][i]) else ""

    # Calculate scores
    scores = scorer.score(reference_text, candidate_summary)
    
    # Store F-measures
    results.append({
        'rouge1': scores['rouge1'].fmeasure,
        'rouge2': scores['rouge2'].fmeasure,
        'rougeL': scores['rougeL'].fmeasure
    })

# --- RESULTS ---
results_df = pd.DataFrame(results)

print("\n" + "="*30)
print("FINAL AVERAGE ROUGE SCORES")
print("="*30)
# Multiply by 100 to see percentages
print(results_df.mean() * 100) 

# Optional: Save per-document scores
results_df.to_csv('rouge_scores_led.csv', index=False)