import pandas as pd
import scanpy as sc
import numpy as np
from scGIST import scGIST
from scGIST import test_classifier, get_priority_score_list

# path to the AnnData h5ad file
file_path = "/data/users1/dkim195/graphFeatureSelect/data/one_section_hemi_0926.h5ad"

train_mask = np.load("/data/users1/dkim195/graphFeatureSelect/data/masks_one_sec/train_mask.npy")
val_mask = np.load("/data/users1/dkim195/graphFeatureSelect/data/masks_one_sec/val_mask.npy")
test_mask = np.load("/data/users1/dkim195/graphFeatureSelect/data/masks_one_sec/test_mask.npy")

train_val_mask = np.logical_or(train_mask, val_mask)

adata = sc.read_h5ad(file_path)

label_column = 'subclass'

n_genes = adata.X.shape[1]
n_classes = adata.obs[label_column].unique().size

panel_size = 80
gist = scGIST()
gist.create_model(n_genes, n_classes, panel_size=panel_size, alpha=1.5)
gist.compile_model()
gist.train_model(adata, label_column, verbose=0, epochs=200, train_mask=train_mask, val_mask=val_mask)

markers = gist.get_markers_names(adata, verbose=0, plot_weights=True)
print(markers)


markers_indices = gist.get_markers_indices()
print(markers_indices)
accuracy, f1 = test_classifier(adata, label_column, markers=markers_indices, train_val_mask=train_val_mask, test_mask = test_mask)

print(f"Panel size: {panel_size}")
print(f'Accuracy: {accuracy}, F1-score: {f1}')