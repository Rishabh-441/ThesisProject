import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def analyze_legal_elements_filtered(file_path):
    data_points = []
    
    print(f"--- Processing: {os.path.basename(file_path)} ---")
    
    # 1. Load Data (ONLY PREAMBLE)
    try:
        with open(file_path, 'r') as f:
            for line in f:
                if not line.strip(): 
                    continue
                
                entry = json.loads(line)
                case_type = entry.get('case_type', 'Unknown')
                role_analysis = entry.get('role_analysis', {})
                
                for role, stats in role_analysis.items():
                    
                    # ✅ KEEP ONLY PREAMBLE
                    if role.upper() != "PREAMBLE":
                        continue
                        
                    if 'word_compression_ratio' in stats:
                        data_points.append({
                            'Case_Type': case_type,
                            'Element': role,
                            'Compression': stats['word_compression_ratio']
                        })
    except Exception as e:
        print(f"Error: {e}")
        return

    if not data_points:
        print("No valid PREAMBLE data found.")
        return

    df = pd.DataFrame(data_points)

    # 2. Calculate Averages
    avg_df = df.groupby(['Case_Type', 'Element'])['Compression'].mean().reset_index()
    
    pivot_table = avg_df.pivot(index='Case_Type', columns='Element', values='Compression')
    print("\n--- Average Compression Ratio (%) for PREAMBLE per Case Type ---")
    print(pivot_table.round(2))
    print("-" * 65)

    # 3. Visualization
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    
    ax = sns.barplot(
        data=avg_df, 
        x='Case_Type', 
        y='Compression', 
        palette='viridis'
    )

    plt.axhline(0, color='black', linewidth=1.5, alpha=0.7)
    plt.title('PREAMBLE Compression by Case Type', fontsize=14, pad=20)
    plt.ylabel('Average Word Compression Ratio (%)', fontsize=12)
    plt.xlabel('Case Type', fontsize=12)
    plt.xticks(rotation=30)

    for p in ax.patches:
        h = p.get_height()
        if not pd.isna(h):
            ax.annotate(f'{h:.1f}%', 
                        (p.get_x() + p.get_width() / 2., h), 
                        ha='center', va='center', 
                        xytext=(0, 10 if h > 0 else -10), 
                        textcoords='offset points', 
                        fontsize=9, fontweight='bold')

    plt.tight_layout()
    
    output_img = 'generated_data/preamble_compression_results.png'
    output_csv = 'generated_data/preamble_compression_results.csv'
    plt.savefig(output_img, dpi=300)
    avg_df.to_csv(output_csv, index=False)
    
    print(f"\n[Success] Graph saved to: {os.path.abspath(output_img)}")
    print(f"[Success] Data saved to: {os.path.abspath(output_csv)}")
    
    plt.show()

if __name__ == "__main__":
    PATH = '/home/rishabh/ThesisProject/Rhetorical Role Lableling/generated_data/legal_case_type_analysis_incremental.jsonl'
    analyze_legal_elements_filtered(PATH)
