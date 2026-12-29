import pandas as pd
import glob
import os
import re

def merge_csvs():
    # Find all files matching the pattern embedding_sweep_validation_*.csv
    csv_files = glob.glob("embedding_sweep_validation_llada_*.csv")
    
    if not csv_files:
        print("No files found matching 'embedding_sweep_validation_*.csv'")
        return

    all_dfs = []
    
    for file_path in csv_files:
        print(f"Processing {file_path}...")
        
        # Extract the embedder ID from the filename (e.g., '01' from 'embedding_sweep_validation_01.csv')
        # We look for the part after the last underscore and before .csv
        match = re.search(r"validation_(\w+)\.csv", file_path)
        if match:
            embedder_id = match.group(1)
        else:
            embedder_id = "unknown"
            
        # Read the CSV
        df = pd.read_csv(file_path)
        
        # Add the Embedder column at the beginning
        df.insert(0, "Embedder", embedder_id)
        
        all_dfs.append(df)
    
    # Merge all DataFrames
    merged_df = pd.concat(all_dfs, ignore_index=True)
    
    # Save the result
    output_name = "merged_sweep_results_llada.csv"
    merged_df.to_csv(output_name, index=False)
    
    print("-" * 50)
    print(f"Successfully merged {len(all_dfs)} files into {output_name}")
    print("-" * 50)
    
    # Print a small summary (Average R2 per Embedder for max_at)
    if "Target" in merged_df.columns and "R2 (log)" in merged_df.columns:
        summary = merged_df[merged_df["Target"] == "max_at"].groupby("Embedder")["R2 (log)"].max().sort_values(ascending=False)
        print("\nBest R2 (log) for 'max_at' per Embedder:")
        print(summary)

if __name__ == "__main__":
    merge_csvs()
