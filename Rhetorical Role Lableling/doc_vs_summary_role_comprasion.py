import pandas as pd
import ast
import json
import torch
import torch.nn as nn
from opennyai import Pipeline
from opennyai.utils import Data

def patch_load_state_dict():
    """Forces strict=False for BERT/HSLN models to prevent position_ids errors."""
    original_load = nn.Module.load_state_dict
    def patched_load(self, state_dict, strict=True):
        if "Bert" in self.__class__.__name__ or "HSLN" in self.__class__.__name__:
            return original_load(self, state_dict, strict=False)
        return original_load(self, state_dict, strict=strict)
    nn.Module.load_state_dict = patched_load

def get_text(val):
    """Parses text from CSV, handling stringified lists."""
    try:
        return "".join(ast.literal_eval(val))
    except:
        return str(val)

def count_words(text):
    return len(text.split())

def main():
    # 1. APPLY PATCH FIRST
    patch_load_state_dict()

    # Paths
    INPUT_CSV = '/home/rishabh/ThesisProject/DataCreation/merged_processed_output.csv'
    META_CSV = '/home/rishabh/ThesisProject/DataCreation/generated_data/case_types_only.csv'
    FINAL_JSONL = 'legal_case_type_analysis_incremental.jsonl'

    # 2. Load Data
    print(f"Loading raw data...")
    df = pd.read_csv(INPUT_CSV)[:3000]
    df_meta = pd.read_csv(META_CSV)[:3000]
    
    if 'doc_id' not in df_meta.columns:
        df_meta['doc_id'] = df_meta.index

    # 3. Initialize Pipeline once
    print("Initializing OpenNYAI Pipeline...")
    pipeline = Pipeline(components=['Rhetorical_Role'], use_gpu=torch.cuda.is_available())

    # 4. Batch Processing Configuration
    BATCH_SIZE = 50  # Process 50 pairs (100 segments) at a time
    total_docs = len(df)
    
    print(f"Starting Batch Processing: {total_docs} documents in batches of {BATCH_SIZE}...")

    # 5. Open file in APPEND mode to be safe
    with open(FINAL_JSONL, 'a', encoding='utf-8') as f:
        for start_idx in range(0, total_docs, BATCH_SIZE):
            end_idx = min(start_idx + BATCH_SIZE, total_docs)
            batch_df = df.iloc[start_idx:end_idx]
            
            # Prepare segments for this batch
            batch_texts = []
            for _, row in batch_df.iterrows():
                batch_texts.append(get_text(row['document']))
                batch_texts.append(get_text(row['summary']))

            # Run Pipeline for this batch
            print(f"Processing Batch {start_idx//BATCH_SIZE + 1}: Docs {start_idx} to {end_idx-1}...")
            data_obj = Data(batch_texts)
            results = pipeline(data_obj)

            # Process the results of this batch
            for i in range(0, len(results), 2):
                # Calculate global doc_id
                current_doc_id = start_idx + (i // 2)
                
                doc_annotations = results[i]['annotations']
                sum_annotations = results[i+1]['annotations']
                
                case_type = df_meta.iloc[current_doc_id]['case_type'] if current_doc_id < len(df_meta) else "Unknown"

                role_data = {}
                total_words_doc = 0
                total_words_sum = 0

                # Aggregate Document
                for ann in doc_annotations:
                    role = ann['labels'][0]
                    text = ann['text'].strip()
                    total_words_doc += count_words(text)
                    if role not in role_data:
                        role_data[role] = {"doc_sentences": [], "sum_sentences": []}
                    role_data[role]["doc_sentences"].append(text)

                # Aggregate Summary
                for ann in sum_annotations:
                    role = ann['labels'][0]
                    text = ann['text'].strip()
                    total_words_sum += count_words(text)
                    if role not in role_data:
                        role_data[role] = {"doc_sentences": [], "sum_sentences": []}
                    role_data[role]["sum_sentences"].append(text)

                # Build Role Metrics
                role_metrics = {}
                for role, content in role_data.items():
                    combined_doc = " ".join(content["doc_sentences"])
                    combined_sum = " ".join(content["sum_sentences"])
                    
                    s_doc, s_sum = len(content["doc_sentences"]), len(content["sum_sentences"])
                    w_doc, w_sum = count_words(combined_doc), count_words(combined_sum)
                    
                    role_metrics[role] = {
                        "sentences_in_doc": s_doc,
                        "sentences_in_summary": s_sum,
                        "sentence_compression_ratio": round(((s_doc - s_sum)/s_doc*100), 2) if s_doc > 0 else 0,
                        "words_in_doc": w_doc,
                        "words_in_summary": w_sum,
                        "word_compression_ratio": round(((w_doc - w_sum)/w_doc*100), 2) if w_doc > 0 else 0,
                        "combined_doc_text": combined_doc,
                        "combined_summary_text": combined_sum
                    }
                
                total_word_compression = ((total_words_doc - total_words_sum) / total_words_doc * 100) if total_words_doc > 0 else 0

                # Build Document Result
                doc_result = {
                    "document_id": int(current_doc_id),
                    "case_type": case_type,
                    "total_words_in_doc": total_words_doc,
                    "total_words_in_summary": total_words_sum,
                    "total_doc_word_compression": round(total_word_compression, 2),
                    "role_analysis": role_metrics
                }
                
                # Write to file
                f.write(json.dumps(doc_result) + "\n")
            
            # Flush after every batch
            f.flush()
            print(f"Batch completed. Progress: {end_idx}/{total_docs} documents saved.")

    print(f"Success! Final analysis saved to '{FINAL_JSONL}'")

if __name__ == "__main__":
    main()