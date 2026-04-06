import pandas as pd
import ast

def generate_panel(parquet_path):
    # Load the metadata
    df = pd.read_parquet(parquet_path)
    
    unique_genes = set()
    
    # Iterate through the non-null rows of variant_sequence
    for val in df['variant_sequence'].dropna():
        # Handle string representations of lists (e.g. "['A2M', 'ABL1']")
        if isinstance(val, str):
            try:
                genes = ast.literal_eval(val)
            except (ValueError, SyntaxError):
                continue
        # Handle actual Python lists
        elif isinstance(val, list):
            genes = val
        # Handle numpy arrays if present
        else:
            try:
                genes = list(val)
            except TypeError:
                continue
                
        # Add genes to our unique set
        for gene in genes:
            if isinstance(gene, str) and gene.strip():
                unique_genes.add(gene.strip())
                
    # Sort alphabetically for consistency
    return sorted(list(unique_genes))

if __name__ == '__main__':
    # Extract the unique genes
    genes = generate_panel('metadata.parquet')
    
    print(f"# Total unique genes found in dataset: {len(genes)}\n")
    print("REFERENCE_GENE_PANEL: List[str] = [")
    
    # Format and print the list in chunks (8 genes per line) for clean code formatting
    for i in range(0, len(genes), 8):
        chunk = genes[i:i+8]
        formatted_line = "    " + ", ".join(f'"{g}"' for g in chunk) + ","
        print(formatted_line)
        
    print("]")