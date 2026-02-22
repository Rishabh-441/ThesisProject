import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def analyze_legal_elements_filtered(file_path):
    data_points = []
    
    print(f"--- Processing: {os.path.basename(file_path)} ---")
    
    try:
        with open(file_path, 'r') as f:
            for line in f:
                if not line.strip(): 
                    continue
                
                entry = json.loads(line)
                case_type = entry.get('case_type', 'Unknown')
                role_analysis = entry.get('role_analysis', {})
                
                for role, stats in role_analysis.items():
                    summary_wc = stats.get('summary_word_count', 0)
                    original_wc = stats.get('original_word_count', 0)
                    raw_ratio = stats.get('word_compression_ratio', 0.0)

                    # --- LOGIC START ---
                    if summary_wc == 0 and original_wc > 0:
                        # Case 1: Element was completely deleted/omitted
                        compression_val = 100.0
                    elif raw_ratio < 0:
                        # Case 2: Summary is LONGER than original (e.g., Preamble expansion)
                        # We cap this at 0 because 0% of the text was "compressed"
                        compression_val = 0.0
                    else:
                        # Case 3: Standard compression (between 0 and 100)
                        compression_val = raw_ratio
                    # --- LOGIC END ---

                    data_points.append({
                        'Case_Type': case_type,
                        'Element': role,
                        'Compression': compression_val
                    })
                    
    except Exception as e:
        print(f"Error: {e}")
        return

    if not data_points:
        print("No valid data found.")
        return

    df = pd.DataFrame(data_points)

    # Calculate Averages
    avg_df = df.groupby(['Case_Type', 'Element'])['Compression'].mean().reset_index()
    
    # Display the result table
    pivot_table = avg_df.pivot(index='Case_Type', columns='Element', values='Compression')
    print("\n--- Average Compression Ratio (%) [Capped 0-100] ---")
    print(pivot_table.round(2))

    # Generate Visualization
    plt.figure(figsize=(14, 8))
    sns.set_theme(style="whitegrid")
    
    # Using a specific order if you want to keep elements consistent
    ax = sns.barplot(
        data=avg_df, 
        x='Element', 
        y='Compression', 
        hue='Case_Type', 
        palette='magma'
    )

    # Set Y-axis limit strictly 0-100 for clean visualization
    plt.ylim(0, 110) 
    plt.title('Rhetorical Element Compression (Capped 0-100%)', fontsize=14, pad=20)
    plt.ylabel('Average Compression Ratio (%)', fontsize=12)
    plt.xlabel('Rhetorical Role', fontsize=12)
    plt.xticks(rotation=45)

    # Add labels on top of bars
    for p in ax.patches:
        h = p.get_height()
        if not pd.isna(h):
            ax.annotate(f'{h:.1f}%', 
                        (p.get_x() + p.get_width() / 2., h), 
                        ha='center', va='center', 
                        xytext=(0, 9), 
                        textcoords='offset points', 
                        fontsize=8, fontweight='bold')

    plt.tight_layout()
    
    # Save Outputs
    os.makedirs('generated_data', exist_ok=True)
    plt.savefig('generated_data/element_compression_results_complete.png', dpi=300)
    avg_df.to_csv('generated_data/element_compression_results_complete.csv', index=False)
    
    print(f"\n[Success] Graph and CSV updated with capped values.")
    plt.show()

if __name__ == "__main__":
    PATH = '/home/rishabh/ThesisProject/Rhetorical Role Lableling/generated_data/legal_case_type_analysis_incremental.jsonl'
    analyze_legal_elements_filtered(PATH)