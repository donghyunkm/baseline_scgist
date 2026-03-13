import pandas as pd
import scanpy as sc

from scGIST import scGIST
from scGIST import test_classifier, get_priority_score_list

# path to the AnnData h5ad file
file_path = "/data/users1/dkim195/graphFeatureSelect/data/train.h5ad"


test_path= "/data/users1/dkim195/graphFeatureSelect/data/test.h5ad"

adata = sc.read_h5ad(file_path)
adata_test = sc.read_h5ad(test_path)

label_column = 'subclass'

cell_type_counts = adata.obs[label_column].value_counts()
print("Original cell type counts:\n", cell_type_counts)

cell_types_to_remove = cell_type_counts[cell_type_counts < 2].index.tolist()
print("\nCell types to be removed:\n", cell_types_to_remove)

# 3. Filter the AnnData object.
# Use a boolean mask to keep only the cells whose 'cell_type' is NOT in the list of types to remove.
adata_filtered = adata[~adata.obs[label_column].isin(cell_types_to_remove)].copy()

# test filter
# cell_type_counts_test = adata_test.obs[label_column].value_counts()
# print("Original cell type counts:\n", cell_type_counts_test)

# cell_types_to_remove_test = cell_type_counts_test[cell_type_counts_test < 2].index.tolist()
# print("\nCell types to be removed:\n", cell_types_to_remove_test)


# adata_test_filtered = adata_test[~adata_test.obs[label_column].isin(cell_types_to_remove)].copy()

# adata_test_filtered = adata_test_filtered[~adata_test_filtered.obs[label_column].isin(cell_types_to_remove_test)].copy()

n_genes = adata_filtered.X.shape[1]
n_classes = adata_filtered.obs[label_column].unique().size

panel_size = 40
gist = scGIST()
gist.create_model(n_genes, n_classes, panel_size=panel_size, alpha=1.5)
gist.compile_model()
gist.train_model(adata_filtered, label_column, verbose=0, epochs=200)

markers = gist.get_markers_names(adata_filtered, verbose=0, plot_weights=True)
print(markers)


markers_indices = gist.get_markers_indices()
print(markers_indices)
accuracy, f1 = test_classifier(adata_filtered, label_column, markers=markers_indices)
print(f'Accuracy: {accuracy}, F1-score: {f1}')