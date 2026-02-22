import os
import ast
import pandas as pd
import torch
from tqdm import tqdm
from dotenv import load_dotenv
from huggingface_hub import login
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# 1. Load the token from .env
load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")

if hf_token:
    login(token=hf_token)
else:
    raise ValueError("HUGGINGFACEHUB_ACCESS_TOKEN not found in .env file.")

# 2. Configuration for 4-bit loading
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4"
)

model_id = "meta-llama/Meta-Llama-3-8B-Instruct"

# 3. Load Model & Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=quantization_config,
    device_map="auto"
)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=15,
    temperature=0.01 
)

def classify_legal_document(raw_doc):
    try:
        # Convert list-string to actual text on the fly
        text_list = ast.literal_eval(raw_doc)
        cleaned_text = " ".join(text_list)
    except (ValueError, SyntaxError):
        cleaned_text = str(raw_doc)

    input_text = cleaned_text[:5000]

    messages = [
        {"role": "system", "content": "You are an expert in Indian Law. Classify as 'Criminal' or 'Civil'. Reply ONLY with the word."},
        {"role": "user", "content": f"Document: {input_text}"}
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    outputs = pipe(prompt)
    
    prediction = outputs[0]["generated_text"].split("<|start_header_id|>assistant<|end_header_id|>\n\n")[-1].strip().lower()

    if "criminal" in prediction:
        return "Criminal"
    elif "civil" in prediction:
        return "Civil"
    return "Unclassified"

# 4. Processing and Saving only the Label
def main():
    input_file = 'merged_processed_output.csv'
    output_file = 'generated_data/case_types_only.csv'
    
    try:
        df = pd.read_csv(input_file)
        
        if 'document' not in df.columns:
            print(f"Error: 'document' column not found.")
            return

        print(f"Processing {len(df)} documents...")
        tqdm.pandas()
        
        # We create the new column
        df['case_type'] = df['document'].progress_apply(classify_legal_document)
        
        # --- CRITICAL STEP: Keep only the new labels and any ID column ---
        # If you have an 'id' or 'case_number' column, include it in the list below.
        # Here, I'm keeping only the classification.
        final_df = df[['case_type']] 
        
        final_df.to_csv(output_file, index=False)
        print(f"Success! Classification labels saved to {output_file}")
        
    except FileNotFoundError:
        print(f"Error: {input_file} not found.")

if __name__ == "__main__":
    main()