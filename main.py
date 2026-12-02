import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import argparse
import time

import numpy as np
import pandas as pd
import scanpy as sc
import torch

from RAPID.preprocess import clr_normalize_each_cell, fix_seed, lsi, pca
from RAPID.preprocess import construct_neighbor_graph as construct_neighbor_graph_2M
from RAPID.preprocess_3M import construct_neighbor_graph as construct_neighbor_graph_3M
from RAPID.Train_model_RFM import Train_RFM
from RAPID.Train_model_RFM_3M import Train_RFM_3M
from RAPID.utils import clustering


def _get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(device_arg)


def main(args):
    device = _get_device(args.device)
    print(f"Using device: {device}")

    # read data
    if args.data_type in ["10x", "SPOTS", "Stereo-CITE-seq"]:
        adata_omics1 = sc.read_h5ad(args.file_fold + "adata_RNA.h5ad")
        adata_omics2 = sc.read_h5ad(args.file_fold + "adata_ADT.h5ad")
    elif args.data_type == "Spatial-epigenome-transcriptome":
        adata_omics1 = sc.read_h5ad(args.file_fold + "adata_RNA.h5ad")
        adata_omics2 = sc.read_h5ad(args.file_fold + "adata_peaks_normalized.h5ad")
    elif args.data_type == "Simulation":
        adata_omics1 = sc.read_h5ad(args.file_fold + "adata_RNA.h5ad")
        adata_omics2 = sc.read_h5ad(args.file_fold + "adata_ADT.h5ad")
        adata_omics3 = sc.read_h5ad(args.file_fold + "adata_ATAC.h5ad")
    else:
        raise ValueError(f"Unsupported data_type: {args.data_type}")

    adata_omics1.var_names_make_unique()
    adata_omics2.var_names_make_unique()
    if args.data_type == "Simulation":
        adata_omics3.var_names_make_unique()

    random_seed = args.seed
    fix_seed(random_seed)

    # Preprocess
    if args.data_type == "10x":
        sc.pp.filter_genes(adata_omics1, min_cells=10)
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        sc.pp.scale(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var["highly_variable"]]
        adata_omics1.obsm["feat"] = pca(adata_omics1_high, n_comps=adata_omics2.n_vars - 1)

        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        sc.pp.scale(adata_omics2)
        adata_omics2.obsm["feat"] = pca(adata_omics2, n_comps=adata_omics2.n_vars - 1)
        data = construct_neighbor_graph_2M(adata_omics1, adata_omics2, datatype=args.data_type, Arg=args)

    elif args.data_type == "Spatial-epigenome-transcriptome":
        sc.pp.filter_genes(adata_omics1, min_cells=10)
        sc.pp.filter_cells(adata_omics1, min_genes=200)
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        sc.pp.scale(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var["highly_variable"]]
        adata_omics1.obsm["feat"] = pca(adata_omics1_high, n_comps=50)

        adata_omics2 = adata_omics2[adata_omics1.obs_names].copy()
        if "X_lsi" not in adata_omics2.obsm.keys():
            sc.pp.highly_variable_genes(adata_omics2, flavor="seurat_v3", n_top_genes=3000)
            lsi(adata_omics2, use_highly_variable=False, n_components=51)
        adata_omics2.obsm["feat"] = adata_omics2.obsm["X_lsi"].copy()
        data = construct_neighbor_graph_2M(adata_omics1, adata_omics2, datatype=args.data_type, Arg=args)

    elif args.data_type == "SPOTS":
        sc.pp.filter_genes(adata_omics1, min_cells=10)
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        sc.pp.scale(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var["highly_variable"]]
        adata_omics1.obsm["feat"] = pca(adata_omics1_high, n_comps=adata_omics2.n_vars - 1)

        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        sc.pp.scale(adata_omics2)
        adata_omics2.obsm["feat"] = pca(adata_omics2, n_comps=adata_omics2.n_vars - 1)
        data = construct_neighbor_graph_2M(adata_omics1, adata_omics2, datatype=args.data_type, Arg=args)

    elif args.data_type == "Stereo-CITE-seq":
        sc.pp.filter_genes(adata_omics1, min_cells=10)
        sc.pp.filter_cells(adata_omics1, min_genes=80)
        sc.pp.filter_genes(adata_omics2, min_cells=50)
        adata_omics2 = adata_omics2[adata_omics1.obs_names].copy()
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var["highly_variable"]]
        adata_omics1.obsm["feat"] = pca(adata_omics1_high, n_comps=adata_omics2.n_vars - 1)

        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        adata_omics2.obsm["feat"] = pca(adata_omics2, n_comps=adata_omics2.n_vars - 1)
        data = construct_neighbor_graph_2M(adata_omics1, adata_omics2, datatype=args.data_type, Arg=args)

    elif args.data_type == "Simulation":
        n_protein = adata_omics2.n_vars
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var["highly_variable"]]
        adata_omics1.obsm["feat"] = pca(adata_omics1_high, n_comps=n_protein)

        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        adata_omics2.obsm["feat"] = pca(adata_omics2, n_comps=n_protein)

        sc.pp.highly_variable_genes(adata_omics3, flavor="seurat_v3", n_top_genes=3000)
        lsi(adata_omics3, use_highly_variable=False, n_components=n_protein + 1)
        adata_omics3.obsm["feat"] = adata_omics3.obsm["X_lsi"].copy()


        data = construct_neighbor_graph_3M(adata_omics1, adata_omics2, adata_omics3)

    # define and train model
    if args.data_type == "Simulation":
        model = Train_RFM_3M(data, datatype=args.data_type, device=device, Arg=args)
    else:
        model = Train_RFM(data, datatype=args.data_type, device=device, Arg=args)

    start_time = time.time()
    output = model.train()
    end_time = time.time()
    print("Training time: ", end_time - start_time)

    adata = adata_omics1.copy()
    adata.obsm["emb_latent_omics1"] = output["emb_latent_omics1"].copy()
    adata.obsm["emb_latent_omics2"] = output["emb_latent_omics2"].copy()
    if args.data_type == "Simulation":
        adata.obsm["emb_latent_omics3"] = output["emb_latent_omics3"].copy()
    adata.obsm["COMBINED"] = output["COMBINED"].copy()
    adata.obsm["RAPID"] = output["RAPID"].copy()

    rep_key = args.embedding_key
    if rep_key not in adata.obsm:
        raise ValueError(f"embedding_key={rep_key} not in adata.obsm; available={list(adata.obsm.keys())}")

    # Clustering on selected embedding.
    tool = args.cluster_tool
    clustering(adata, key=rep_key, add_key="RAPID_cluster", n_clusters=args.n_clusters, method=tool, use_pca=True)
    label = adata.obs["RAPID_cluster"]

    if args.data_type == "Simulation":
        ids = label.index.astype(str).str[:4]
        int_list = [int(num_str) for num_str in ids]
        label_list = [-1 for _ in range(len(int_list))]
        for i in range(len(int_list)):
            label_list[int_list[i]] = label[i]
        spot_size = 60
    else:
        label_list = label.tolist()
        spot_size = 20

    os.makedirs(os.path.dirname(args.txt_out_path) or ".", exist_ok=True)
    with open(args.txt_out_path, "w") as f:
        for num in label_list:
            f.write(f"{num}\n")

    if args.save_h5ad:
        os.makedirs(os.path.dirname(args.h5ad_out_path) or ".", exist_ok=True)
        adata.write_h5ad(args.h5ad_out_path)

    # Save radii for diagnostics.
    radius_dict = {k: v for k, v in output.items() if k.startswith("radius_")}
    if radius_dict:
        radius_df = pd.DataFrame(radius_dict, index=adata.obs_names)
        os.makedirs(os.path.dirname(args.radius_out_path) or ".", exist_ok=True)
        radius_df.to_csv(args.radius_out_path)

    # visualization
    if args.data_type == "Stereo-CITE-seq":
        adata.obsm["spatial"][:, 1] = -1 * adata.obsm["spatial"][:, 1]
    elif args.data_type == "SPOTS":
        adata.obsm["spatial"] = np.rot90(np.rot90(np.rot90(np.array(adata.obsm["spatial"])).T).T).T
        adata.obsm["spatial"][:, 1] = -1 * adata.obsm["spatial"][:, 1]

    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(args.vis_out_path) or ".", exist_ok=True)
    fig, ax_list = plt.subplots(1, 2, figsize=(7, 3))
    sc.pp.neighbors(adata, use_rep=rep_key, n_neighbors=args.umap_neighbors)
    sc.tl.umap(adata)
    sc.pl.umap(
        adata,
        color="RAPID_cluster",
        ax=ax_list[0],
        title=f"{rep_key} UMAP",
        s=spot_size,
        show=False,
    )
    sc.pl.embedding(
        adata,
        basis="spatial",
        color="RAPID_cluster",
        ax=ax_list[1],
        title=f"{rep_key} spatial",
        s=spot_size,
        show=False,
    )
    plt.tight_layout(w_pad=0.3)
    plt.savefig(args.vis_out_path, dpi=300)
    print(f"Saved clustering labels to {args.txt_out_path}")
    print(f"Saved visualization to {args.vis_out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAPID")
    parser.add_argument("--file_fold", type=str, required=True, help="Path to data folder")
    parser.add_argument(
        "--data_type",
        type=str,
        choices=["10x", "Spatial-epigenome-transcriptome", "SPOTS", "Stereo-CITE-seq", "Simulation"],
        required=True,
    )
    parser.add_argument("--n_clusters", type=int, required=True, help="n_clusters for final clustering")
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda:0, cuda:1, ...")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--epochs", type=int, default=0, help="Override dataset default when >0")

    parser.add_argument("--init_k", type=int, default=10, help="initial K for RAPID dynamic prototype clustering")
    parser.add_argument("--KNN_k", type=int, default=20, help="KNN_k")
    parser.add_argument("--alpha", type=float, default=0.9, help="EMA coefficient for graph reference")
    parser.add_argument("--cl_weight", type=float, default=1, help="dynamic prototype contrastive loss weight")
    parser.add_argument("--cl_warmup", type=int, default=10, help="epoch to start R5 dynamic prototype contrastive loss")
    parser.add_argument("--cl_stage", type=int, default=10, help="epoch interval to refresh R5 split-merge prototypes")
    parser.add_argument("--RNA_weight", type=float, default=5, help="RNA reconstruction weight")
    parser.add_argument("--ADT_weight", type=float, default=5, help="ADT/ATAC reconstruction weight")
    parser.add_argument("--tau", type=float, default=2, help="temperature")

    parser.add_argument("--rfm_lambda_rad", type=float, default=0.1, help="weight of radial structural calibration")
    parser.add_argument("--rfm_lambda_ang", type=float, default=0.1, help="weight of angular prototype alignment")
    parser.add_argument("--rfm_lambda_fm", type=float, default=0.0, help="weight of polar flow matching; start with 0 or 0.01")
    parser.add_argument("--rfm_warmup", type=int, default=10, help="epoch to start pseudo-label RFM losses")
    parser.add_argument("--rfm_flow_warmup", type=int, default=20, help="epoch to start flow matching")
    parser.add_argument("--rfm_proto_interval", type=int, default=10, help="pseudo-label refresh interval")
    parser.add_argument("--rfm_n_clusters", type=int, default=0, help="pseudo cluster count; 0 means use n_clusters")
    parser.add_argument("--rfm_conf_thresh", type=float, default=0.6, help="confidence threshold for angular/FM losses")
    parser.add_argument("--rfm_gamma", type=float, default=10.0, help="angular cosine logit scale")
    parser.add_argument("--rfm_radial_tau", type=float, default=1.0, help="radius reliability weight")
    parser.add_argument("--rfm_curvature", type=float, default=0.0, help="constant curvature for angular metric factor")
    parser.add_argument("--rfm_dropout", type=float, default=0.0, help="dropout in polar projection heads")
    parser.add_argument("--rfm_flow_pairs", type=int, default=1024, help="max spot pairs for flow matching")
    parser.add_argument("--rfm_use_ot", type=int, default=0, help="1: class-conditioned OT coupling; 0: spot-wise pairs")
    parser.add_argument("--rfm_ot_epsilon", type=float, default=0.05)
    parser.add_argument("--rfm_ot_iters", type=int, default=30)
    parser.add_argument("--rfm_spatial_weight", type=float, default=0.0, help="spatial coordinate term in OT cost")
    parser.add_argument("--rfm_degree_weight", type=float, default=0.0, help="dynamic graph degree term in OT cost")
    parser.add_argument("--rfm_log_interval", type=int, default=10)

    parser.add_argument("--embedding_key", type=str, default="RAPID", choices=["COMBINED", "RAPID"])
    parser.add_argument("--cluster_tool", type=str, default="mclust", choices=["mclust", "leiden", "louvain"])
    parser.add_argument("--umap_neighbors", type=int, default=500)
    parser.add_argument("--vis_out_path", type=str, default="results/RAPID.png")
    parser.add_argument("--txt_out_path", type=str, default="results/RAPID.txt")
    parser.add_argument("--radius_out_path", type=str, default="results/RAPID_radius.csv")
    parser.add_argument("--save_h5ad", action="store_true")
    parser.add_argument("--h5ad_out_path", type=str, default="results/RAPID.h5ad")

    args = parser.parse_args()
    if args.epochs <= 0:
        # Let Train_RFM use dataset-specific defaults by deleting the override-like value.
        delattr(args, "epochs")
    main(args)
