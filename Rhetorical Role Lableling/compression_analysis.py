import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def analyze_legal_elements_filtered(file_path):
    data_points = []
    
    print(f"--- Processing: {os.path.basename(file_path)} ---")
    
    # 1. Load and Filter Data
    try:
        with open(file_path, 'r') as f:
            for line in f:
                if not line.strip(): 
                    continue
                
                entry = json.loads(line)
                case_type = entry.get('case_type', 'Unknown')
                role_analysis = entry.get('role_analysis', {})
                
                for role, stats in role_analysis.items():
                    # # SKIP PREAMBLE (Case-insensitive check)
                    # if role.upper() == "PREAMBLE":
                    #     continue
                        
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
        print("No valid data found (excluding Preamble).")
        return

    df = pd.DataFrame(data_points)

    # 2. Calculate Averages by Case Type and Element
    # This specifically addresses your request for "average of compression for each type of element of each kind of case"
    avg_df = df.groupby(['Case_Type', 'Element'])['Compression'].mean().reset_index()
    
    # Display the result table in terminal
    pivot_table = avg_df.pivot(index='Case_Type', columns='Element', values='Compression')
    print("\n--- Average Compression Ratio (%) per Element per Case Type ---")
    print(pivot_table.round(2))
    print("-" * 65)

    # 3. Generate Comparative Visualization
    plt.figure(figsize=(14, 8))
    sns.set_theme(style="whitegrid")
    
    # Plotting: Elements on X, Compression on Y, Case Types as different colors
    ax = sns.barplot(
        data=avg_df, 
        x='Element', 
        y='Compression', 
        hue='Case_Type', 
        palette='viridis'
    )

    # Aesthetics
    plt.axhline(0, color='black', linewidth=1.5, alpha=0.7) # Zero line
    plt.title('Rhetorical Element Compression by Case Type (Excluding Preamble)', fontsize=14, pad=20)
    plt.ylabel('Average Word Compression Ratio (%)', fontsize=12)
    plt.xlabel('Rhetorical Role / Element', fontsize=12)
    plt.xticks(rotation=45)
    plt.legend(title='Case Type', loc='upper right')

    # Add numeric labels to each bar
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
    
    # Save Outputs
    output_img = 'generated_data/element_compression_results.png'
    output_csv = 'generated_data/element_compression_results_complete.csv'
    plt.savefig(output_img, dpi=300)
    avg_df.to_csv(output_csv, index=False)
    
    print(f"\n[Success] Graph saved to: {os.path.abspath(output_img)}")
    print(f"[Success] Data saved to: {os.path.abspath(output_csv)}")
    
    plt.show()

if __name__ == "__main__":
    # Ensure this path is correct for your local environment
    PATH = '/home/rishabh/ThesisProject/Rhetorical Role Lableling/generated_data/legal_case_type_analysis_incremental.jsonl'
    analyze_legal_elements_filtered(PATH)