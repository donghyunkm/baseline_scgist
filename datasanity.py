import pandas as pd
import scanpy as sc
import torch
import numpy as np
# path to the AnnData h5ad file
file_path = "/data/users1/dkim195/graphFeatureSelect/data/one_section_hemi_0926.h5ad"
adata = sc.read_h5ad(file_path)

cell_type_col = adata.obs["subclass"]
cell_type_counts = cell_type_col.value_counts()
print("cell type counts", cell_type_counts) # length 128
valid_cell_types = cell_type_counts[cell_type_counts >= 5].index
print("valid cell types ", valid_cell_types) # length 128
mask = cell_type_col.isin(valid_cell_types)
unvalid_cell_types = cell_type_counts[cell_type_counts < 5].index
print("unvalid cell types ", unvalid_cell_types) 
# unvalid cell types  CategoricalIndex([], categories=['001 CLA-EPd-CTX Car3 Glut', '002 IT EP-CLA Glut', '003 L5/6 IT TPE-ENT Glut', '004 L6 IT CTX Glut', ..., '332 SMC NN', '333 Endo NN', '334 Microglia NN', '335 BAM NN'], ordered=False, dtype='category', name='subclass')


train_mask = torch.load("/data/users1/dkim195/graphFeatureSelect/data/masks_one_sec/test_mask.pt")
val_mask = torch.load("/data/users1/dkim195/graphFeatureSelect/data/masks_one_sec/val_mask.pt")
test_mask = torch.load("/data/users1/dkim195/graphFeatureSelect/data/masks_one_sec/test_mask.pt")
print("train mask ", train_mask.shape)