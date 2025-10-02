import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Try to import seaborn, use matplotlib if not available
try:
    import seaborn as sns
    HAS_SEABORN = True
    sns.set_palette("husl")
except ImportError:
    print("⚠️  Seaborn not found. Using matplotlib only for visualizations.")
    HAS_SEABORN = False

# -------------------------------
# rpy2 imports (updated for rpy2 >= 3.6)
# -------------------------------
try:
    import rpy2.robjects as ro
    from rpy2.robjects import conversion, default_converter
    from rpy2.robjects import pandas2ri
    from rpy2.robjects.packages import importr
    from rpy2.robjects.conversion import localconverter
    
    # Set up pandas <-> R conversion (new way for rpy2 >= 3.6)
    with localconverter(default_converter + pandas2ri.converter):
        pass  # This sets up the converter
    
    R_AVAILABLE = True
    print("✅ rpy2 loaded successfully!")
    
except ImportError as e:
    print(f"⚠️  rpy2 not available: {e}")
    print("DESeq2 analysis will be skipped. Proceeding with Python-only analysis...")
    R_AVAILABLE = False
except Exception as e:
    print(f"⚠️  rpy2 setup failed: {e}")
    print("DESeq2 analysis will be skipped. Proceeding with Python-only analysis...")
    R_AVAILABLE = False

# Import R packages (only if R is available)
if R_AVAILABLE:
    try:
        deseq2 = importr("DESeq2")
        base = importr("base")
        stats = importr("stats")
        print("✅ R packages loaded successfully!")
    except Exception as e:
        print(f"⚠️  R packages not available: {e}")
        print("Make sure DESeq2 is installed in R. Proceeding with Python-only analysis...")
        R_AVAILABLE = False

print("🧬 Complete RNA-seq Analysis Pipeline")
print("="*50)

# -------------------------------
# Step 1: Load counts matrix
# -------------------------------
print("Loading counts matrix...")
counts = pd.read_csv("counts_matrix.tabular", sep="\t", index_col=0)
print("✅ Count matrix loaded successfully!")
print("Top rows of counts matrix:")
print(counts.head())
print(f"Count matrix shape: {counts.shape}")

# -------------------------------
# Step 2: Create metadata
# -------------------------------
print("\nCreating metadata...")
metadata = pd.DataFrame({
    'condition': ['Healthy', 'PreChemo', 'PostChemo']  # adjust as needed
}, index=counts.columns)
print("✅ Metadata created!")
print("\nMetadata:")
print(metadata)

# -------------------------------
# Step 3: Data Quality Control
# -------------------------------
print("\n" + "="*50)
print("DATA QUALITY CONTROL")
print("="*50)

# Library sizes
lib_sizes = counts.sum(axis=0)
print("\nLibrary sizes:")
for sample, size in lib_sizes.items():
    print(f"{sample}: {size:,} counts")

# Basic statistics
print(f"\nTotal genes: {counts.shape[0]:,}")
print(f"Genes with zero counts in all samples: {(counts.sum(axis=1) == 0).sum():,}")

# Filter low-count genes (optional but recommended)
# Keep genes with at least 1 count in at least 1 sample
genes_to_keep = (counts > 0).sum(axis=1) >= 1
counts_filtered = counts[genes_to_keep]
print(f"Genes before filtering: {counts.shape[0]:,}")
print(f"Genes after filtering: {counts_filtered.shape[0]:,}")
# Total counts per sample BEFORE filtering
lib_sizes_before = counts.sum(axis=0)
print("\nLibrary sizes BEFORE filtering:")
for sample, size in lib_sizes_before.items():
    print(f"{sample}: {size:,} counts")

# Total counts per sample AFTER filtering
lib_sizes_after = counts_filtered.sum(axis=0)
print("\nLibrary sizes AFTER filtering:")
for sample, size in lib_sizes_after.items():
    print(f"{sample}: {size:,} counts")


# -------------------------------
# Step 4: DESeq2 Analysis Setup
# -------------------------------
print("\n" + "="*50)
if R_AVAILABLE:
    print("DESEQ2 ANALYSIS")
else:
    print("PYTHON-ONLY ANALYSIS (DESeq2 not available)")
print("="*50)

if R_AVAILABLE:
    # Convert to R objects using new converter method
    try:
        with localconverter(default_converter + pandas2ri.converter):
            counts_r = ro.conversion.py2rpy(counts_filtered.astype(int))
            metadata_r = ro.conversion.py2rpy(metadata)

        # Set row and column names in R
        counts_r.rownames = ro.StrVector(counts_filtered.index)
        counts_r.colnames = ro.StrVector(counts_filtered.columns)
        metadata_r.rownames = ro.StrVector(metadata.index)
        
        # Create DESeq2 dataset
        print("\nCreating DESeq2 dataset...")
        
        # Note: This will give a warning about no replicates, but will still create the object
        dds = deseq2.DESeqDataSetFromMatrix(
            countData=counts_r,
            colData=metadata_r,
            design=ro.Formula("~ condition")
        )
        
        print("DESeq2 dataset created successfully!")
        
        # Check if we have replicates
        sample_counts = metadata['condition'].value_counts()
        has_replicates = all(count >= 2 for count in sample_counts)
        
        if not has_replicates:
            print("\n⚠️  WARNING: No biological replicates detected!")
            print("Statistical testing will be limited or impossible.")
            print("Proceeding with exploratory analysis...")
            
            # For single samples, we can still do some analysis
            # but need to be careful about interpretation
            
            # Normalize counts using DESeq2's methods
            print("\nNormalizing counts...")
            dds = deseq2.estimateSizeFactors(dds)
            normalized_counts_r = deseq2.counts(dds, normalized=True)
            
            with localconverter(default_converter + pandas2ri.converter):
                normalized_counts = ro.conversion.rpy2py(normalized_counts_r)
            
            normalized_counts = pd.DataFrame(
                normalized_counts,
                index=counts_filtered.index,
                columns=counts_filtered.columns
            )
            
            print("Normalization completed!")
            
        else:
            # Full DESeq2 analysis with replicates
            print("\nRunning full DESeq2 analysis...")
            dds = deseq2.DESeq(dds)
            
            # Get normalized counts
            normalized_counts_r = deseq2.counts(dds, normalized=True)
            with localconverter(default_converter + pandas2ri.converter):
                normalized_counts = ro.conversion.rpy2py(normalized_counts_r)
            
            normalized_counts = pd.DataFrame(
                normalized_counts,
                index=counts_filtered.index,
                columns=counts_filtered.columns
            )
            
            print("DESeq2 analysis completed!")
            
            # Extract results for pairwise comparisons
            print("\nExtracting differential expression results...")
            
            # Example: Healthy vs PreChemo
            results_healthy_vs_prechemo = deseq2.results(dds, contrast=ro.StrVector(["condition", "PreChemo", "Healthy"]))
            
            # Convert to pandas
            results_df = pd.DataFrame({
                'baseMean': np.array(results_healthy_vs_prechemo.rx2('baseMean')),
                'log2FoldChange': np.array(results_healthy_vs_prechemo.rx2('log2FoldChange')),
                'lfcSE': np.array(results_healthy_vs_prechemo.rx2('lfcSE')),
                'stat': np.array(results_healthy_vs_prechemo.rx2('stat')),
                'pvalue': np.array(results_healthy_vs_prechemo.rx2('pvalue')),
                'padj': np.array(results_healthy_vs_prechemo.rx2('padj'))
            }, index=counts_filtered.index)
            
            # Filter significant genes
            significant_genes = results_df[(results_df['padj'] < 0.05) & (abs(results_df['log2FoldChange']) > 1)]
            print(f"Significant genes (padj < 0.05, |log2FC| > 1): {len(significant_genes)}")

    except Exception as e:
        print(f"❌ DESeq2 analysis failed: {e}")
        print("\nFalling back to manual normalization...")
        R_AVAILABLE = False
        
if not R_AVAILABLE:
    # Manual normalization as fallback
    print("\nUsing Python-only analysis...")
    # Simple CPM (Counts Per Million) normalization
    normalized_counts = counts_filtered.div(counts_filtered.sum(axis=0) / 1e6, axis=1)
    print("Manual normalization completed!")
    has_replicates = False

# Log transformation for visualization (add pseudocount)
log_counts = np.log2(normalized_counts + 1)
print("✅ Log2 transformation completed!")

# -------------------------------
# Step 5: Calculate Fold Changes (with annotations)
# -------------------------------
print("\n" + "="*50)
print("FOLD CHANGE ANALYSIS")
print("="*50)

fold_changes = pd.DataFrame(index=counts_filtered.index)

# Calculate log2 fold changes between conditions
sample_names = counts_filtered.columns.tolist()
if len(sample_names) >= 2:
    # All pairwise comparisons
    for i in range(len(sample_names)):
        for j in range(i+1, len(sample_names)):
            sample1, sample2 = sample_names[i], sample_names[j]
            fc_name = f"{sample2.replace('.bam', '')}_vs_{sample1.replace('.bam', '')}"
            fold_changes[fc_name] = log_counts[sample2] - log_counts[sample1]
            print(f"✅ Calculated: {fc_name}")

print(f"Total comparisons: {fold_changes.shape[1]}")

# Create a quick annotation lookup function
def get_gene_annotation_quick(ensembl_id):
    """Quick annotation lookup for immediate display"""
    # Clean ID (remove version)
    clean_id = ensembl_id.split('.')[0]
    
    # Common cancer/housekeeping genes for quick lookup
    quick_annotations = {
        'ENSG00000141510': 'TP53 (tumor protein p53)',
        'ENSG00000012048': 'BRCA1 (BRCA1 DNA repair associated)',
        'ENSG00000139618': 'BRCA2 (BRCA2 DNA repair associated)', 
        'ENSG00000136997': 'MYC (MYC proto-oncogene)',
        'ENSG00000146648': 'EGFR (epidermal growth factor receptor)',
        'ENSG00000091831': 'ESR1 (estrogen receptor 1)',
        'ENSG00000111640': 'GAPDH (glyceraldehyde-3-phosphate dehydrogenase)',
        'ENSG00000075624': 'ACTB (actin beta)',
        'ENSG00000198947': 'DMD (dystrophin)',
        'ENSG00000225880': 'MALAT1 (metastasis associated lung adenocarcinoma transcript 1)',
        'ENSG00000188157': 'AGRN (agrin)',
        'ENSG00000221978': 'LINC00115 (long intergenic non-protein coding RNA 115)',
        'ENSG00000187634': 'SAMD11 (sterile alpha motif domain containing 11)',
        'ENSG00000188976': 'NOC2L (NOC2 like nucleolar associated transcriptional repressor)',
        'ENSG00000187961': 'KLHL17 (kelch like family member 17)',
        'ENSG00000187583': 'PLEKHN1 (pleckstrin homology domain containing N1)',
        'ENSG00000248527': 'AL627309.1 (novel transcript)',
        # Add more as needed from your common genes
    }
    
    return quick_annotations.get(clean_id, f"{clean_id} (Unknown)")

# Find top differentially expressed genes with annotations
print("\nTop 10 genes by absolute fold change (with annotations):")
print("="*70)

for col in fold_changes.columns:
    top_genes = fold_changes[col].abs().nlargest(10)
    print(f"\n🧬 {col.upper()}:")
    print("-" * 65)
    print(f"{'Rank':<4} {'Gene':<20} {'Symbol/Name':<25} {'FC':<8} {'Dir':<3}")
    print("-" * 65)
    
    for rank, (gene, fc_abs) in enumerate(top_genes.items(), 1):
        fc_actual = fold_changes.loc[gene, col]
        direction = "↑" if fc_actual > 0 else "↓"
        annotation = get_gene_annotation_quick(gene)
        
        # Truncate gene ID and annotation for display
        gene_short = gene[:18] + '..' if len(gene) > 20 else gene
        annotation_short = annotation[:23] + '..' if len(annotation) > 25 else annotation
        
        print(f"{rank:<4} {gene_short:<20} {annotation_short:<25} {fc_actual:<8.2f} {direction:<3}")
    
    print("-" * 65)

# Also save detailed annotated results to file
print(f"\nSaving detailed fold change results...")

for col in fold_changes.columns:
    # Get all genes sorted by absolute fold change
    all_genes_sorted = fold_changes[col].abs().sort_values(ascending=False)
    
    # Create detailed results with annotations
    detailed_results = []
    for gene in all_genes_sorted.index:
        fc_value = fold_changes.loc[gene, col]
        annotation = get_gene_annotation_quick(gene)
        
        detailed_results.append({
            'Ensembl_ID': gene,
            'Gene_Annotation': annotation,
            'Log2_Fold_Change': fc_value,
            'Abs_Fold_Change': abs(fc_value),
            'Direction': 'Upregulated' if fc_value > 0 else 'Downregulated',
            'Linear_Fold_Change': 2**abs(fc_value),
            'Mean_Expression_Sample1': log_counts.iloc[:, 0].loc[gene] if col.endswith('_vs_Healthy') else log_counts.iloc[:, 1].loc[gene],
            'Mean_Expression_Sample2': log_counts.iloc[:, 1].loc[gene] if col.endswith('_vs_Healthy') and col.startswith('PreChemo') else log_counts.iloc[:, 2].loc[gene]
        })
    
    # Save to CSV
    results_df = pd.DataFrame(detailed_results)
    filename = f'detailed_fold_changes_{col}.csv'
    results_df.to_csv(filename, index=False)
    print(f"✅ Saved: {filename}")

print(f"\n📊 FOLD CHANGE SUMMARY:")
print(f"   • Annotation source: Built-in database + Ensembl ID")
print(f"   • Display format: Gene Symbol (Full Name)")
print(f"   • Direction: ↑ = Upregulated, ↓ = Downregulated") 
print(f"   • Files saved with complete gene lists and annotations")

# -------------------------------
# Step 6: Exploratory Data Analysis
# -------------------------------
print("\n" + "="*50)
print("EXPLORATORY DATA ANALYSIS")
print("="*50)

# Calculate gene variability
gene_var = log_counts.var(axis=1)
print(f"Most variable gene: {gene_var.idxmax()} (variance: {gene_var.max():.2f})")
print(f"Least variable gene: {gene_var.idxmin()} (variance: {gene_var.min():.2f})")

# Sample correlations
correlation_matrix = log_counts.corr()
print(f"\nSample correlations:")
print(correlation_matrix.round(3))

# -------------------------------
# Step 7: Multi-Page Visualizations (2 plots per page)
# -------------------------------
print("\n" + "="*50)
print("GENERATING VISUALIZATIONS (2 per page)")
print("="*50)

# Set up plotting parameters
plt.style.use('default')
if HAS_SEABORN:
    sns.set_palette("husl")

# PAGE 1: Library Sizes and Sample Correlations
print("Creating Page 1: Library Sizes & Sample Correlations...")
fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# 1. Library size comparison
bars = ax1.bar(range(len(lib_sizes)), lib_sizes.values, 
               color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
ax1.set_title('Library Sizes', fontsize=14, fontweight='bold')
ax1.set_ylabel('Total Counts', fontsize=12)
ax1.set_xlabel('Samples', fontsize=12)
ax1.set_xticks(range(len(lib_sizes)))
ax1.set_xticklabels([name.replace('.bam', '') for name in lib_sizes.index], rotation=45)
# Add value labels on bars
for i, (bar, value) in enumerate(zip(bars, lib_sizes.values)):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + value*0.01, 
             f'{value:,}', ha='center', va='bottom', fontsize=10)

# 2. Sample correlation heatmap
if HAS_SEABORN:
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                square=True, fmt='.3f', ax=ax2, cbar_kws={'shrink': 0.8})
else:
    im = ax2.imshow(correlation_matrix, cmap='coolwarm', aspect='equal')
    plt.colorbar(im, ax=ax2, shrink=0.8)
    ax2.set_xticks(range(len(correlation_matrix.columns)))
    ax2.set_xticklabels([name.replace('.bam', '') for name in correlation_matrix.columns], rotation=45)
    ax2.set_yticks(range(len(correlation_matrix.index)))
    ax2.set_yticklabels([name.replace('.bam', '') for name in correlation_matrix.index])
    # Add correlation values
    for i in range(len(correlation_matrix.index)):
        for j in range(len(correlation_matrix.columns)):
            ax2.text(j, i, f'{correlation_matrix.iloc[i,j]:.3f}', 
                    ha='center', va='center', 
                    color='white' if abs(correlation_matrix.iloc[i,j]) > 0.5 else 'black')

ax2.set_title('Sample Correlations', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('page1_library_correlations.png', dpi=300, bbox_inches='tight')
plt.show()

# PAGE 2: PCA Plot and Top Variable Genes Heatmap
print("Creating Page 2: PCA & Variable Genes Heatmap...")
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# 3. PCA plot
# Use top 1000 most variable genes for PCA
top_variable_genes = gene_var.nlargest(min(1000, len(gene_var))).index
pca_data = log_counts.loc[top_variable_genes].T

if len(pca_data) > 1:  # Need at least 2 samples for PCA
    pca = PCA(n_components=min(2, len(pca_data)))
    pca_result = pca.fit_transform(pca_data)
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    for i, (idx, row) in enumerate(metadata.iterrows()):
        ax1.scatter(pca_result[i, 0], pca_result[i, 1], 
                   c=colors[i % len(colors)], s=120, 
                   label=f"{idx.replace('.bam', '')} ({row['condition']})",
                   edgecolors='black', linewidth=1)
    
    ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
    if pca_result.shape[1] > 1:
        ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
    ax1.set_title('PCA Plot', fontsize=14, fontweight='bold')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
else:
    ax1.text(0.5, 0.5, 'Need >1 sample for PCA', ha='center', va='center', transform=ax1.transAxes)
    ax1.set_title('PCA Plot (Not Available)', fontsize=14, fontweight='bold')

# 4. Top variable genes heatmap (improved - top 25 for better readability)
top_25_variable = gene_var.nlargest(25).index
heatmap_data = log_counts.loc[top_25_variable]

# Z-score normalization for better visualization
heatmap_data_zscore = heatmap_data.sub(heatmap_data.mean(axis=1), axis=0).div(heatmap_data.std(axis=1), axis=0)
heatmap_data_zscore = heatmap_data_zscore.fillna(0)  # Handle genes with zero variance

if HAS_SEABORN:
    sns.heatmap(heatmap_data_zscore, cmap='RdYlBu_r', center=0, 
                xticklabels=[name.replace('.bam', '') for name in heatmap_data_zscore.columns], 
                yticklabels=[gene[:15] + '...' if len(gene) > 15 else gene for gene in heatmap_data_zscore.index], 
                cbar_kws={'label': 'Z-score', 'shrink': 0.8}, ax=ax2)
else:
    im = ax2.imshow(heatmap_data_zscore, cmap='RdYlBu_r', aspect='auto')
    plt.colorbar(im, ax=ax2, label='Z-score', shrink=0.8)
    ax2.set_xticks(range(len(heatmap_data_zscore.columns)))
    ax2.set_xticklabels([name.replace('.bam', '') for name in heatmap_data_zscore.columns], rotation=45)
    ax2.set_yticks(range(len(heatmap_data_zscore.index)))
    ax2.set_yticklabels([gene[:15] + '...' if len(gene) > 15 else gene for gene in heatmap_data_zscore.index])

ax2.set_title(f'Top {len(top_25_variable)} Variable Genes', fontsize=14, fontweight='bold')
ax2.set_xlabel('Samples', fontsize=12)

plt.tight_layout()
plt.savefig('page2_pca_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

# PAGE 3: Expression Distribution and Fold Change Distribution
print("Creating Page 3: Expression & Fold Change Distributions...")
fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# 5. Expression distribution
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
for i, col in enumerate(log_counts.columns):
    ax1.hist(log_counts[col], bins=50, alpha=0.7, 
             label=col.replace('.bam', ''), color=colors[i % len(colors)],
             density=True)
ax1.set_xlabel('log2(CPM + 1)', fontsize=12)
ax1.set_ylabel('Density', fontsize=12)
ax1.set_title('Expression Distribution', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 6. Fold change distribution
if not fold_changes.empty:
    colors_fc = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
    for i, col in enumerate(fold_changes.columns):
        ax2.hist(fold_changes[col].dropna(), bins=50, alpha=0.7, 
                 label=col.replace('_vs_', ' vs '), color=colors_fc[i % len(colors_fc)],
                 density=True)
    ax2.set_xlabel('log2 Fold Change', fontsize=12)
    ax2.set_ylabel('Density', fontsize=12)
    ax2.set_title('Fold Change Distribution', fontsize=14, fontweight='bold')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.axvline(x=0, color='black', linestyle='--', alpha=0.5)
    ax2.grid(True, alpha=0.3)
else:
    ax2.text(0.5, 0.5, 'No fold changes calculated', ha='center', va='center', transform=ax2.transAxes)
    ax2.set_title('Fold Change Distribution', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('page3_distributions.png', dpi=300, bbox_inches='tight')
plt.show()

# BONUS PAGE 4: Enhanced Gene Analysis
print("Creating Page 4: Enhanced Gene Analysis...")
fig4, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Top 10 genes by fold change (if available)
if not fold_changes.empty and len(fold_changes.columns) > 0:
    first_comparison = fold_changes.columns[0]
    top_10_fc = fold_changes[first_comparison].abs().nlargest(10)
    
    # Create a bar plot of fold changes
    colors_bar = ['#FF6B6B' if x > 0 else '#4ECDC4' for x in fold_changes.loc[top_10_fc.index, first_comparison]]
    bars = ax1.barh(range(len(top_10_fc)), fold_changes.loc[top_10_fc.index, first_comparison], 
                    color=colors_bar)
    ax1.set_yticks(range(len(top_10_fc)))
    ax1.set_yticklabels([gene[:20] + '...' if len(gene) > 20 else gene for gene in top_10_fc.index])
    ax1.set_xlabel('log2 Fold Change', fontsize=12)
    ax1.set_title(f'Top 10 Genes by Fold Change\n({first_comparison.replace("_", " ")})', fontsize=14, fontweight='bold')
    ax1.axvline(x=0, color='black', linestyle='-', alpha=0.5)
    ax1.grid(True, alpha=0.3)
    
    # Add value labels
    for i, (bar, value) in enumerate(zip(bars, fold_changes.loc[top_10_fc.index, first_comparison])):
        ax1.text(value + (0.1 if value > 0 else -0.1), bar.get_y() + bar.get_height()/2, 
                f'{value:.2f}', ha='left' if value > 0 else 'right', va='center', fontsize=9)

# Gene expression levels for top variable genes
top_10_var = gene_var.nlargest(10).index
expr_data = normalized_counts.loc[top_10_var]

# Create a grouped bar plot
x = np.arange(len(top_10_var))
width = 0.25
colors_expr = ['#FF6B6B', '#4ECDC4', '#45B7D1']

for i, col in enumerate(expr_data.columns):
    values = np.log2(expr_data[col] + 1)  # Log transform for better visualization
    ax2.bar(x + i*width, values, width, 
            label=col.replace('.bam', ''), color=colors_expr[i], alpha=0.8)

ax2.set_xlabel('Genes', fontsize=12)
ax2.set_ylabel('log2(CPM + 1)', fontsize=12)
ax2.set_title('Expression Levels: Top 10 Variable Genes', fontsize=14, fontweight='bold')
ax2.set_xticks(x + width)
ax2.set_xticklabels([gene[:15] + '...' if len(gene) > 15 else gene for gene in top_10_var], 
                   rotation=45, ha='right')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('page4_gene_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Summary of saved files
print("\n" + "="*50)
print("VISUALIZATION SUMMARY")
print("="*50)
print("✅ Created 4 pages of visualizations:")
print("   📄 Page 1: page1_library_correlations.png")
print("   📄 Page 2: page2_pca_heatmap.png") 
print("   📄 Page 3: page3_distributions.png")
print("   📄 Page 4: page4_gene_analysis.png")
print("\nEach page contains 2 high-quality plots for clearer viewing!")

# -------------------------------
# Step 8: Results Export
# -------------------------------
print("\n" + "="*50)
print("EXPORTING RESULTS")
print("="*50)

# Save results
print("Saving results...")
normalized_counts.to_csv('normalized_counts_cpm.csv')
log_counts.to_csv('log2_normalized_counts.csv')

if not fold_changes.empty:
    fold_changes.to_csv('fold_changes_log2.csv')
    print("✅ fold_changes_log2.csv")

correlation_matrix.to_csv('sample_correlations.csv')

# Save top variable genes
top_variable_df = pd.DataFrame({
    'gene_id': top_variable_genes,
    'variance': gene_var[top_variable_genes],
    'mean_expression': log_counts.loc[top_variable_genes].mean(axis=1)
})
top_variable_df.to_csv('top_variable_genes.csv', index=False)

# Create summary report
summary_stats = pd.DataFrame({
    'Sample': counts.columns,
    'Library_Size': lib_sizes.values,
    'Genes_Detected': (counts > 0).sum().values,
    'Mean_Expression': log_counts.mean().values,
    'Median_Expression': log_counts.median().values
})
summary_stats.to_csv('sample_summary_stats.csv', index=False)

print("✅ Files saved:")
print("- normalized_counts_cpm.csv")
print("- log2_normalized_counts.csv")
print("- sample_correlations.csv") 
print("- top_variable_genes.csv")
print("- sample_summary_stats.csv")
print("- page1_library_correlations.png")
print("- page2_pca_heatmap.png")
print("- page3_distributions.png")
print("- page4_gene_analysis.png")

# -------------------------------
# Step 9: Analysis Summary & Interpretation
# -------------------------------
print("\n" + "="*50)
print("ANALYSIS SUMMARY")
print("="*50)

print(f"📊 Dataset Overview:")
print(f"   • Total genes analyzed: {counts_filtered.shape[0]:,}")
print(f"   • Total samples: {counts_filtered.shape[1]}")
print(f"   • Conditions: {', '.join(metadata['condition'].tolist())}")
print(f"   • Library sizes range: {lib_sizes.min():,} - {lib_sizes.max():,}")

print(f"\n🧬 Expression Overview:")
print(f"   • Most variable gene: {gene_var.idxmax()}")
print(f"   • Highest correlation: {correlation_matrix.values[np.triu_indices_from(correlation_matrix.values, k=1)].max():.3f}")
print(f"   • Lowest correlation: {correlation_matrix.values[np.triu_indices_from(correlation_matrix.values, k=1)].min():.3f}")

if not fold_changes.empty:
    print(f"\n📈 Fold Change Summary:")
    for col in fold_changes.columns:
        max_up = fold_changes[col].max()
        max_down = fold_changes[col].min()
        print(f"   • {col}: {max_up:.2f} (max up) / {max_down:.2f} (max down)")

print(f"\n⚠️  Important Notes:")
if R_AVAILABLE and has_replicates:
    print("   • Full DESeq2 statistical analysis completed")
    print("   • Statistical significance testing performed")
    print("   • Results are publication-ready")
else:
    print("   • This is exploratory analysis only (no biological replicates)")
    print("   • No statistical significance testing performed")
    print("   • Results should be validated with proper experimental design")
    print("   • Use findings to generate hypotheses for future studies")

print(f"\n🎯 Next Steps:")
print("   1. Examine top variable genes for biological relevance")
print("   2. Look up functions of highly differentially expressed genes")
print("   3. Consider pathway enrichment analysis")
print("   4. Plan validation with qPCR or additional samples")
if not (R_AVAILABLE and has_replicates):
    print("   5. Design follow-up study with biological replicates")

print(f"\n✅ Analysis completed successfully!")
print("="*50)
# -------------------------------
# Step 10: Gene Annotation
# -------------------------------
print("\n" + "="*50)
print("GENE ANNOTATION")
print("="*50)

# Check for required packages
try:
    import requests
    import json
    import time
    HAS_ANNOTATION_TOOLS = True
    print("✅ Annotation tools available!")
except ImportError as e:
    print(f"⚠️  Annotation tools not available: {e}")
    print("Install requests: pip install requests")
    HAS_ANNOTATION_TOOLS = False

if HAS_ANNOTATION_TOOLS:
    
    def get_gene_annotations_ensembl(gene_ids, chunk_size=100):
        """
        Get gene annotations from Ensembl REST API
        Returns: DataFrame with gene annotations
        """
        annotations = []
        
        # Clean gene IDs (remove version numbers)
        clean_ids = [gene_id.split('.')[0] for gene_id in gene_ids if gene_id and isinstance(gene_id, str)]
        
        print(f"Annotating {len(clean_ids)} genes...")
        
        # Process in chunks to avoid API rate limits
        for i in range(0, len(clean_ids), chunk_size):
            chunk = clean_ids[i:i+chunk_size]
            print(f"Processing chunk {i//chunk_size + 1}/{(len(clean_ids)-1)//chunk_size + 1}...")
            
            try:
                # Ensembl REST API lookup
                server = "https://rest.ensembl.org"
                ext = "/lookup/id"
                headers = {"Content-Type": "application/json", "Accept": "application/json"}
                
                data = json.dumps({"ids": chunk})
                response = requests.post(server + ext, headers=headers, data=data, timeout=30)
                
                if response.ok:
                    results = response.json()
                    if results:
                        for gene_id, info in results.items():
                            if info and isinstance(info, dict):
                                annotation = {
                                    'Ensembl_ID': gene_id,
                                    'Gene_Symbol': info.get('display_name', 'Unknown'),
                                    'Gene_Name': info.get('description', 'No description'),
                                    'Chromosome': info.get('seq_region_name', 'Unknown'),
                                    'Start': info.get('start', 'Unknown'),
                                    'End': info.get('end', 'Unknown'),
                                    'Strand': info.get('strand', 'Unknown'),
                                    'Biotype': info.get('biotype', 'Unknown')
                                }
                                annotations.append(annotation)
                            else:
                                # Add placeholder for failed annotation
                                annotations.append({
                                    'Ensembl_ID': gene_id,
                                    'Gene_Symbol': 'Unknown',
                                    'Gene_Name': 'Annotation failed',
                                    'Chromosome': 'Unknown',
                                    'Start': 'Unknown',
                                    'End': 'Unknown',
                                    'Strand': 'Unknown',
                                    'Biotype': 'Unknown'
                                })
                    else:
                        print(f"⚠️  Empty response for chunk {i//chunk_size + 1}")
                        for gene_id in chunk:
                            annotations.append({
                                'Ensembl_ID': gene_id,
                                'Gene_Symbol': 'Unknown',
                                'Gene_Name': 'API response empty',
                                'Chromosome': 'Unknown',
                                'Start': 'Unknown',
                                'End': 'Unknown',
                                'Strand': 'Unknown',
                                'Biotype': 'Unknown'
                            })
                else:
                    print(f"⚠️  API request failed for chunk {i//chunk_size + 1}: Status {response.status_code}")
                    for gene_id in chunk:
                        annotations.append({
                            'Ensembl_ID': gene_id,
                            'Gene_Symbol': 'Unknown',
                            'Gene_Name': 'API request failed',
                            'Chromosome': 'Unknown',
                            'Start': 'Unknown',
                            'End': 'Unknown',
                            'Strand': 'Unknown',
                            'Biotype': 'Unknown'
                        })
                
                # Rate limiting - be nice to the API
                time.sleep(0.5)
                
            except Exception as e:
                print(f"⚠️  Error processing chunk {i//chunk_size + 1}: {e}")
                for gene_id in chunk:
                    annotations.append({
                        'Ensembl_ID': gene_id,
                        'Gene_Symbol': 'Unknown',
                        'Gene_Name': f'Error: {str(e)[:50]}',
                        'Chromosome': 'Unknown',
                        'Start': 'Unknown',
                        'End': 'Unknown',
                        'Strand': 'Unknown',
                        'Biotype': 'Unknown'
                    })
        
        return pd.DataFrame(annotations)
    
    def create_local_annotation_backup():
        """
        Create a local annotation database for common genes
        This serves as backup when API fails
        """
        common_genes = {
            # Cancer-related genes
            'ENSG00000141510': {'symbol': 'TP53', 'name': 'tumor protein p53', 'biotype': 'protein_coding'},
            'ENSG00000012048': {'symbol': 'BRCA1', 'name': 'BRCA1, DNA repair associated', 'biotype': 'protein_coding'},
            'ENSG00000139618': {'symbol': 'BRCA2', 'name': 'BRCA2, DNA repair associated', 'biotype': 'protein_coding'},
            'ENSG00000136997': {'symbol': 'MYC', 'name': 'MYC proto-oncogene', 'biotype': 'protein_coding'},
            'ENSG00000146648': {'symbol': 'EGFR', 'name': 'epidermal growth factor receptor', 'biotype': 'protein_coding'},
            'ENSG00000091831': {'symbol': 'ESR1', 'name': 'estrogen receptor 1', 'biotype': 'protein_coding'},
            'ENSG00000198947': {'symbol': 'DMD', 'name': 'dystrophin', 'biotype': 'protein_coding'},
            # Housekeeping genes
            'ENSG00000111640': {'symbol': 'GAPDH', 'name': 'glyceraldehyde-3-phosphate dehydrogenase', 'biotype': 'protein_coding'},
            'ENSG00000075624': {'symbol': 'ACTB', 'name': 'actin beta', 'biotype': 'protein_coding'},
            'ENSG00000204531': {'symbol': 'POU5F1', 'name': 'POU class 5 homeobox 1', 'biotype': 'protein_coding'},
        }
        return common_genes
    
    # Get top genes to annotate
    print("Selecting genes for annotation...")
    
    # Get top variable genes
    top_100_variable = gene_var.nlargest(100).index.tolist()
    
    # Get top fold change genes (if available)
    top_fc_genes = []
    if not fold_changes.empty:
        for col in fold_changes.columns:
            top_up = fold_changes[col].nlargest(25).index.tolist()
            top_down = fold_changes[col].nsmallest(25).index.tolist()
            top_fc_genes.extend(top_up + top_down)
        top_fc_genes = list(set(top_fc_genes))
    
    # Combine and deduplicate
    all_genes_to_annotate = list(set(top_100_variable + top_fc_genes))
    print(f"Total genes to annotate: {len(all_genes_to_annotate)}")
    
    # Limit to reasonable number for API (to avoid timeouts)
    genes_for_annotation = all_genes_to_annotate[:50]  # Limit to 50 for demo
    print(f"Annotating top {len(genes_for_annotation)} genes...")
    
    # Get annotations
    print("Fetching gene annotations from Ensembl...")
    gene_annotations = get_gene_annotations_ensembl(genes_for_annotation, chunk_size=25)
    
    print(f"✅ Successfully annotated {len(gene_annotations)} genes")
    
    # Save basic annotations
    gene_annotations.to_csv('gene_annotations.csv', index=False)
    print("✅ Gene annotations saved to: gene_annotations.csv")
    
    # Create annotated results files
    print("\nCreating annotated results files...")
    
    # 1. Annotated variable genes
    if 'top_variable_df' in locals():
        # Merge with annotations
        annotated_variable = top_variable_df.merge(
            gene_annotations[['Ensembl_ID', 'Gene_Symbol', 'Gene_Name', 'Biotype']], 
            left_on='gene_id', right_on='Ensembl_ID', how='left'
        )
        
        # Fill missing annotations
        annotated_variable['Gene_Symbol'].fillna('Unknown', inplace=True)
        annotated_variable['Gene_Name'].fillna('No annotation available', inplace=True)
        annotated_variable['Biotype'].fillna('Unknown', inplace=True)
        
        # Reorder columns
        cols = ['gene_id', 'Gene_Symbol', 'Gene_Name', 'Biotype', 'variance', 'mean_expression']
        if len(annotated_variable.columns) > len(cols):
            # Add any additional columns (like fold changes)
            extra_cols = [col for col in annotated_variable.columns if col not in cols and col != 'Ensembl_ID']
            cols.extend(extra_cols)
        
        annotated_variable = annotated_variable[cols]
        annotated_variable.to_csv('annotated_variable_genes.csv', index=False)
        print("✅ Annotated variable genes saved to: annotated_variable_genes.csv")
    
    # 2. Annotated fold change genes (if available)
    if not fold_changes.empty:
        fc_genes_for_annotation = [gene for gene in genes_for_annotation if gene in fold_changes.index]
        
        if fc_genes_for_annotation:
            fc_annotations = gene_annotations[gene_annotations['Ensembl_ID'].isin([g.split('.')[0] for g in fc_genes_for_annotation])]
            
            # Create detailed fold change results with annotations
            annotated_fc_results = []
            
            for gene in fc_genes_for_annotation:
                gene_clean = gene.split('.')[0]
                annotation = fc_annotations[fc_annotations['Ensembl_ID'] == gene_clean]
                
                gene_info = {
                    'Ensembl_ID': gene,
                    'Gene_Symbol': annotation['Gene_Symbol'].iloc[0] if len(annotation) > 0 else 'Unknown',
                    'Gene_Name': annotation['Gene_Name'].iloc[0] if len(annotation) > 0 else 'No annotation',
                    'Biotype': annotation['Biotype'].iloc[0] if len(annotation) > 0 else 'Unknown',
                    'Mean_Expression_Healthy': log_counts.loc[gene, 'Healthy.bam'],
                    'Mean_Expression_PreChemo': log_counts.loc[gene, 'PreChemo.bam'],
                    'Mean_Expression_PostChemo': log_counts.loc[gene, 'PostChemo.bam'],
                    'Gene_Variance': gene_var[gene]
                }
                
                # Add fold change values
                for col in fold_changes.columns:
                    gene_info[f'FoldChange_{col}'] = fold_changes.loc[gene, col]
                    gene_info[f'AbsFoldChange_{col}'] = abs(fold_changes.loc[gene, col])
                
                annotated_fc_results.append(gene_info)
            
            annotated_fc_df = pd.DataFrame(annotated_fc_results)
            annotated_fc_df.to_csv('annotated_foldchange_genes.csv', index=False)
            print("✅ Annotated fold change genes saved to: annotated_foldchange_genes.csv")
    
    # 3. Create summary statistics by gene type
    print("\nAnalyzing gene types...")
    
    biotype_summary = gene_annotations['Biotype'].value_counts()
    print(f"\nGene biotype distribution:")
    for biotype, count in biotype_summary.items():
        print(f"  {biotype}: {count}")
    
    # 4. Create visualization of annotated results
    print("\nCreating annotation visualizations...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Gene biotype distribution
    if len(biotype_summary) > 0:
        biotype_summary.plot(kind='bar', ax=ax1, color='skyblue')
        ax1.set_title('Distribution of Gene Biotypes', fontweight='bold')
        ax1.set_xlabel('Biotype')
        ax1.set_ylabel('Number of Genes')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(True, alpha=0.3)
    
    # Plot 2: Expression levels by biotype (if we have protein coding genes)
    protein_coding_genes = gene_annotations[gene_annotations['Biotype'] == 'protein_coding']['Ensembl_ID'].tolist()
    if protein_coding_genes:
        # Find matching genes in our expression data
        matching_genes = [gene for gene in genes_for_annotation if gene.split('.')[0] in protein_coding_genes]
        
        if matching_genes:
            pc_expression = log_counts.loc[matching_genes].mean(axis=1)
            ax2.hist(pc_expression, bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
            ax2.set_title('Expression Distribution\n(Protein Coding Genes)', fontweight='bold')
            ax2.set_xlabel('log2(CPM + 1)')
            ax2.set_ylabel('Frequency')
            ax2.grid(True, alpha=0.3)
    
    # Plot 3: Top annotated genes by expression
    top_annotated = gene_annotations.head(10)
    if len(top_annotated) > 0:
        # Get expression data for these genes
        annotated_gene_ids = [gene for gene in genes_for_annotation 
                             if gene.split('.')[0] in top_annotated['Ensembl_ID'].tolist()][:10]
        
        if annotated_gene_ids:
            expr_means = [log_counts.loc[gene].mean() for gene in annotated_gene_ids]
            symbols = []
            for gene in annotated_gene_ids:
                clean_id = gene.split('.')[0]
                symbol = top_annotated[top_annotated['Ensembl_ID'] == clean_id]['Gene_Symbol']
                symbols.append(symbol.iloc[0] if len(symbol) > 0 else clean_id[:10])
            
            bars = ax3.barh(range(len(symbols)), expr_means, color='coral')
            ax3.set_yticks(range(len(symbols)))
            ax3.set_yticklabels(symbols)
            ax3.set_xlabel('Mean Expression log2(CPM + 1)')
            ax3.set_title('Top Annotated Genes\nby Mean Expression', fontweight='bold')
            ax3.grid(True, alpha=0.3)
            
            # Add expression values as text
            for i, (bar, val) in enumerate(zip(bars, expr_means)):
                ax3.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, 
                        f'{val:.1f}', va='center', fontsize=9)
    
    # Plot 4: Chromosome distribution
    chr_data = gene_annotations['Chromosome'].value_counts()
    if len(chr_data) > 0:
        # Show top 15 chromosomes
        top_chrs = chr_data.head(15)
        top_chrs.plot(kind='bar', ax=ax4, color='lightcoral')
        ax4.set_title('Gene Distribution by Chromosome', fontweight='bold')
        ax4.set_xlabel('Chromosome')
        ax4.set_ylabel('Number of Genes')
        ax4.tick_params(axis='x', rotation=45)
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('gene_annotations_summary.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 5. Create annotated gene lists for GO analysis
    print("\nCreating annotated gene lists for external analysis...")
    
    # Save gene symbols for GO analysis
    successful_annotations = gene_annotations[gene_annotations['Gene_Symbol'] != 'Unknown']
    if len(successful_annotations) > 0:
        # Variable genes with symbols
        with open('variable_genes_symbols.txt', 'w') as f:
            for _, row in successful_annotations.iterrows():
                f.write(f"{row['Gene_Symbol']}\n")
        
        print("✅ Gene symbols saved to: variable_genes_symbols.txt")
        
        # Detailed annotation file
        detailed_annotations = successful_annotations[['Gene_Symbol', 'Gene_Name', 'Biotype', 'Chromosome']].copy()
        detailed_annotations.to_csv('detailed_gene_annotations.csv', index=False)
        print("✅ Detailed annotations saved to: detailed_gene_annotations.csv")
    
    print(f"\n📊 ANNOTATION SUMMARY:")
    print(f"   • Total genes processed: {len(gene_annotations)}")
    print(f"   • Successfully annotated: {len(gene_annotations[gene_annotations['Gene_Symbol'] != 'Unknown'])}")
    print(f"   • Protein coding genes: {len(gene_annotations[gene_annotations['Biotype'] == 'protein_coding'])}")
    print(f"   • Unique biotypes found: {len(biotype_summary)}")
    
    if len(successful_annotations) > 0:
        print(f"\n🧬 TOP ANNOTATED GENES:")
        for _, row in successful_annotations.head(10).iterrows():
            print(f"   • {row['Gene_Symbol']}: {row['Gene_Name'][:60]}...")
    
else:
    print("⚠️  Annotation skipped - install requests package to enable")
    print("Run: pip install requests")

print("\n✅ Gene annotation completed!")
print("="*50)

