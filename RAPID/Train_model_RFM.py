import copy
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from tqdm import tqdm

from .model import RAPID
from .optimal_clustering_HLN import R5
from .preprocess import adjacent_matrix_preprocessing
from .RAPID_modules import (
    OnlinePrototypeState,
    APALoss,
    APALossConfig,
    build_prototypes_from_labels,
)


class Train_RFM:

    def __init__(
        self,
        data,
        datatype,
        device,
        random_seed=2024,
        dim_input=3000,
        dim_output=64,
        Arg=None,
    ):
        self.data = data.copy()
        self.datatype = datatype
        self.device = device
        self.random_seed = random_seed
        self.dim_input = dim_input
        self.dim_output = dim_output
        self.arg = Arg

        # adj
        self.adata_omics1 = self.data["adata_omics1"]
        self.adata_omics2 = self.data["adata_omics2"]
        self.adj = adjacent_matrix_preprocessing(self.adata_omics1, self.adata_omics2)
        self.adj_spatial_omics1 = self.adj["adj_spatial_omics1"].to_dense().to(self.device)
        self.adj_spatial_omics2 = self.adj["adj_spatial_omics2"].to_dense().to(self.device)
        self.adj_feature_omics1 = self.adj["adj_feature_omics1"].to_dense().to(self.device)
        self.adj_feature_omics2 = self.adj["adj_feature_omics2"].to_dense().to(self.device)

        self.paramed_adj_omics1 = Parametered_Graph(self.adj_feature_omics1, self.device).to(self.device)
        self.paramed_adj_omics2 = Parametered_Graph(self.adj_feature_omics2, self.device).to(self.device)

        self.adj_feature_omics1_copy = copy.deepcopy(self.adj_feature_omics1)
        self.adj_feature_omics2_copy = copy.deepcopy(self.adj_feature_omics2)

        self.EMA_coeffi = getattr(Arg, "alpha", 0.9)
        self.clustering = R5(self.datatype, self.arg)
        self.clustering.device = self.device

        # feature
        self.features_omics1 = torch.FloatTensor(self.adata_omics1.obsm["feat"].copy()).to(self.device)
        self.features_omics2 = torch.FloatTensor(self.adata_omics2.obsm["feat"].copy()).to(self.device)

        self.n_cell_omics1 = self.adata_omics1.n_obs
        self.n_cell_omics2 = self.adata_omics2.n_obs

        self.dim_input1 = self.features_omics1.shape[1]
        self.dim_input2 = self.features_omics2.shape[1]
        self.dim_output1 = self.dim_output
        self.dim_output2 = self.dim_output

        if self.datatype == "SPOTS":
            self.epochs = int(getattr(Arg, "epochs", 200))
            self.weight_factors = [Arg.RNA_weight, Arg.ADT_weight]
            self.weight_decay = 5e-3
            self.learning_rate = 0.01
        elif self.datatype == "Stereo-CITE-seq":
            self.epochs = int(getattr(Arg, "epochs", 300))
            self.weight_factors = [Arg.RNA_weight, Arg.ADT_weight]
            self.weight_decay = 5e-2
            self.learning_rate = 0.01
        elif self.datatype == "10x":
            self.learning_rate = 0.01
            self.epochs = int(getattr(Arg, "epochs", 30))
            self.weight_factors = [Arg.RNA_weight, Arg.ADT_weight]
            self.weight_decay = 5e-3
            self.EMA_coeffi = Arg.alpha
        elif self.datatype == "Spatial-epigenome-transcriptome":
            self.epochs = int(getattr(Arg, "epochs", 300))
            self.weight_factors = [Arg.RNA_weight, Arg.ADT_weight]
            self.learning_rate = 0.01
            self.weight_decay = 5e-2
        else:
            self.epochs = int(getattr(Arg, "epochs", 200))
            self.weight_factors = [Arg.RNA_weight, Arg.ADT_weight]
            self.learning_rate = 0.01
            self.weight_decay = 5e-3


        self.modality_names = ["omics1", "omics2"]
        self.proto_state = OnlinePrototypeState()
        self.rfm_warmup = int(getattr(Arg, "rfm_warmup", 10))
        self.rfm_proto_interval = int(getattr(Arg, "rfm_proto_interval", 10))
        n_clusters = int(getattr(Arg, "rfm_n_clusters", 0))
        self.rfm_n_clusters = n_clusters if n_clusters > 0 else int(getattr(Arg, "n_clusters", getattr(Arg, "init_k", 10)))
        self.rfm_config = APALossConfig(
            lambda_ang=float(getattr(Arg, "rfm_lambda_ang", 0.1)),
            gamma=float(getattr(Arg, "rfm_gamma", 10.0)),
            conf_thresh=float(getattr(Arg, "rfm_conf_thresh", 0.6)),
            radial_tau=float(getattr(Arg, "rfm_radial_tau", 1.0)),
            curvature=float(getattr(Arg, "rfm_curvature", 0.0))
        )
        self.rfm_loss_fn = APALoss(self.modality_names, self.rfm_config)
        self.log_interval = int(getattr(Arg, "rfm_log_interval", 10))

        if "spatial" in self.adata_omics1.obsm.keys():
            self.spatial = torch.FloatTensor(np.asarray(self.adata_omics1.obsm["spatial"]).copy()).to(self.device)
        else:
            self.spatial = None

        self.recon_weight = float(getattr(Arg, "recon_weight", 1.0))


    def _refresh_pseudo_state(self, results: Dict[str, torch.Tensor], epoch: int) -> None:
        """Refresh GMM pseudo labels and angular prototypes from combined polar representation."""
        if epoch < self.rfm_warmup:
            return
        if self.proto_state.ready and (epoch % self.rfm_proto_interval != 0):
            return

        with torch.no_grad():
            x = results["v_combined"].detach()
            u = results["u_combined"].detach()
            x_np = x.float().cpu().numpy()
            k = max(2, min(self.rfm_n_clusters, x_np.shape[0] - 1))

            try:
                gmm = GaussianMixture(
                    n_components=k,
                    covariance_type="diag",
                    reg_covar=1e-4,
                    random_state=self.random_seed + epoch,
                )
                gmm.fit(x_np)
                probs = gmm.predict_proba(x_np)
                labels_np = probs.argmax(axis=1).astype(np.int64)
                conf_np = probs.max(axis=1).astype(np.float32)
            except Exception as exc:
                print(f"[RAPID] GMM refresh failed at epoch {epoch}: {exc}. Falling back to KMeans.")
                km = KMeans(n_clusters=k, random_state=self.random_seed + epoch, n_init=10)
                labels_np = km.fit_predict(x_np).astype(np.int64)
                centers = torch.FloatTensor(km.cluster_centers_).to(self.device)
                dist = torch.cdist(x.float(), centers.float(), p=2)
                probs_t = torch.softmax(-dist, dim=1)
                conf_np = probs_t.max(dim=1)[0].detach().cpu().numpy().astype(np.float32)

            labels = torch.LongTensor(labels_np).to(self.device)
            confidence = torch.FloatTensor(conf_np).to(self.device)
            prototypes = build_prototypes_from_labels(u, labels, confidence, k).detach()
            self.proto_state.labels = labels
            self.proto_state.confidence = confidence
            self.proto_state.prototypes = prototypes
            self.proto_state.n_clusters = k
            print(
                f"[RAPID] refreshed pseudo labels at epoch {epoch}: "
                f"K={k}, confident={(confidence >= self.rfm_config.conf_thresh).float().mean().item():.3f}"
            )

    def train(self):
        self.model = RAPID(
            self.dim_input1,
            self.dim_output1,
            self.dim_input2,
            self.dim_output2,
            rfm_dropout=float(getattr(self.arg, "rfm_dropout", 0.0))
        ).to(self.device)
        self.optimizer = torch.optim.SGD(
            list(self.model.parameters())
            + list(self.paramed_adj_omics1.parameters())
            + list(self.paramed_adj_omics2.parameters()),
            lr=self.learning_rate,
            momentum=0.9,
            weight_decay=self.weight_decay,
        )

        self.model.train()
        pbar = tqdm(range(self.epochs))
        for epoch in pbar:
            self.model.train()
            results = self.model(
                self.features_omics1,
                self.features_omics2,
                self.adj_spatial_omics1,
                self.adj_feature_omics1,
                self.adj_spatial_omics2,
                self.adj_feature_omics2,
            )

            loss_recon_omics1 = F.mse_loss(self.features_omics1, results["emb_recon_omics1"])
            loss_recon_omics2 = F.mse_loss(self.features_omics2, results["emb_recon_omics2"])
            recon_loss = self.weight_factors[0] * loss_recon_omics1 + self.weight_factors[1] * loss_recon_omics2

            updated_adj_omics1 = self.paramed_adj_omics1()
            updated_adj_omics2 = self.paramed_adj_omics2()
            loss_fro = (
                torch.norm(updated_adj_omics1 - self.adj_feature_omics1_copy.detach(), p="fro")
                + torch.norm(updated_adj_omics2 - self.adj_feature_omics2_copy.detach(), p="fro")
            ) / 2

            clustering_loss = self.clustering(results["emb_latent_combined"], epoch)
            if not torch.is_tensor(clustering_loss):
                clustering_loss = torch.tensor(float(clustering_loss), device=self.device)

            self._refresh_pseudo_state(results, epoch)
            rfm_loss, rfm_logs = self.rfm_loss_fn(
                results=results,
                proto_state=self.proto_state,
                epoch=epoch,
                spatial=self.spatial,
                adj_feature_by_modality={"omics1": updated_adj_omics1, "omics2": updated_adj_omics2},
            )


            loss = (
                self.recon_weight * recon_loss
                + clustering_loss 
                + loss_fro 
                + rfm_loss
            )
            # loss = clustering_loss + loss_fro + rfm_loss


            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.model.parameters()), max_norm=5.0)
            self.optimizer.step()

            self.adj_feature_omics1 = self.paramed_adj_omics1()
            self.adj_feature_omics2 = self.paramed_adj_omics2()
            self.adj_feature_omics1_copy = self.EMA_coeffi * self.adj_feature_omics1_copy + (
                1 - self.EMA_coeffi
            ) * self.adj_feature_omics1.detach().clone()
            self.adj_feature_omics2_copy = self.EMA_coeffi * self.adj_feature_omics2_copy + (
                1 - self.EMA_coeffi
            ) * self.adj_feature_omics2.detach().clone()

            if epoch % self.log_interval == 0 or epoch == self.epochs - 1:
                pbar.set_description(
                    f"loss={float(loss.detach().cpu()):.4f} "
                    f"recon={float(recon_loss.detach().cpu()):.4f} "
                    f"fro={float(loss_fro.detach().cpu()):.4f} "
                    f"cl={float(clustering_loss.detach().cpu()):.4f} "
                    f"ang={rfm_logs['rfm_ang']:.4f}"
                )

        print("RAPID model training finished!\n")

        start_time = time.time()
        with torch.no_grad():
            self.model.eval()
            results = self.model(
                self.features_omics1,
                self.features_omics2,
                self.adj_spatial_omics1,
                self.adj_feature_omics1,
                self.adj_spatial_omics2,
                self.adj_feature_omics2,
            )
        end_time = time.time()
        print("Infer time: ", end_time - start_time)

        emb_omics1 = F.normalize(results["emb_latent_omics1"], p=2, eps=1e-12, dim=1)
        emb_omics2 = F.normalize(results["emb_latent_omics2"], p=2, eps=1e-12, dim=1)
        emb_combined = F.normalize(results["emb_latent_combined"], p=2, eps=1e-12, dim=1)
        RAPID_combined = F.normalize(results["v_combined"], p=2, eps=1e-12, dim=1)

        output = {
            "emb_latent_omics1": emb_omics1.detach().cpu().numpy(),
            "emb_latent_omics2": emb_omics2.detach().cpu().numpy(),
            "COMBINED": emb_combined.detach().cpu().numpy(),
            "RAPID": RAPID_combined.detach().cpu().numpy(),
            "radius_omics1": results["r_omics1"].detach().cpu().numpy(),
            "radius_omics2": results["r_omics2"].detach().cpu().numpy(),
            "adj_feature_omics1": self.adj_feature_omics1.detach().cpu().numpy(),
        }
        return output


class Parametered_Graph(nn.Module):
    def __init__(self, adj, device):
        super(Parametered_Graph, self).__init__()
        self.adj = adj
        self.device = device
        n = self.adj.shape[0]
        self.paramed_adj_omics = nn.Parameter(torch.FloatTensor(n, n))
        self.paramed_adj_omics.data.copy_(self.adj)

    def forward(self, A=None):
        if A is None:
            adj = (self.paramed_adj_omics + self.paramed_adj_omics.t()) / 2
        else:
            adj = (A + A.t()) / 2
        adj = nn.ReLU(inplace=True)(adj)
        normalized_adj = self._normalize(adj.to(self.device) + torch.eye(adj.shape[0]).to(self.device))
        return normalized_adj.to(self.device)

    def _normalize(self, mx):
        rowsum = mx.sum(1)
        r_inv = rowsum.pow(-1 / 2).flatten()
        r_inv[torch.isinf(r_inv)] = 0.0
        r_mat_inv = torch.diag(r_inv)
        mx = r_mat_inv @ mx
        mx = mx @ r_mat_inv
        return mx
