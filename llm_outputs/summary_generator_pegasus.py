import pandas as pd
import ast
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 1. Setup Model and Tokenizer
device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "nsi319/legal-pegasus"
tokenizer = AutoTokenizer.from_pretrained(model_name)
# Change this line
model = AutoModelForSeq2SeqLM.from_pretrained(model_name, use_safetensors=True).to(device)

def process_with_ast(raw_text):
    try:
        parsed_list = ast.literal_eval(raw_text)
        if isinstance(parsed_list, list):
            return " ".join(parsed_list)
        return str(parsed_list)
    except (ValueError, SyntaxError):
        return str(raw_text).strip()

def summarize_chunk(token_ids):
    input_ids = token_ids[:1024].unsqueeze(0).to(device)
    summary_ids = model.generate(
        input_ids,
        num_beams=4,
        max_length=150, # Slightly shorter per chunk for a tighter paragraph
        min_length=40,
        length_penalty=2.0,
        no_repeat_ngram_size=3
    )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

def get_combined_paragraph_summary(text):
    # 1. Tokenize without truncation first to get the full list
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    full_tokens = inputs["input_ids"][0]
    total_len = len(full_tokens)
    
    # Pegasus limit
    window = 1024
    
    if total_len <= window:
        return summarize_chunk(full_tokens)

    # 2. STRICTLY slice the tokens to ensure they are exactly 1024
    # Head: first 1024
    head = full_tokens[:window]
    
    # Middle: 1024 tokens centered around the midpoint
    mid_start = max(0, (total_len // 2) - (window // 2))
    mid = full_tokens[mid_start : mid_start + window]
    
    # Tail: last 1024
    tail = full_tokens[-window:]

    # 3. Generate summaries for each chunk
    # These calls now send exactly 1024 tokens, preventing the "rubbish" output
    h_sum = summarize_chunk(head)
    m_sum = summarize_chunk(mid)
    t_sum = summarize_chunk(tail)

    # 4. Clean and combine
    combined = f"{h_sum} {m_sum} {t_sum}".replace("\n", " ").strip()
    return combined

# --- Main Execution ---
df = pd.read_csv('/home/rishabh/ThesisProject/DataCreation/merged_processed_output.csv')[:1]

for index, row in df.iterrows():
    raw_doc = row['document'] 
    formatted_doc = process_with_ast(raw_doc)
    
    print(f"--- Summarizing Document {index+1} ---")
    final_paragraph = get_combined_paragraph_summary(formatted_doc)
    
    print(final_paragraph)
    print("\n" + "="*50 + "\n")