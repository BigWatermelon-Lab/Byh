#!/usr/bin/env bash
set -e

python main.py \
  --epochs 100 \
  --init_k 10 \
  --file_fold ./Data/HLN/ \
  --data_type 10x \
  --n_clusters 10 \
  --cl_warmup 20 \
  --cl_stage 20 \
  --rfm_lambda_rad 0.0 \
  --rfm_lambda_ang 0.05 \
  --rfm_lambda_fm 0.0 \
  --rfm_warmup 20 \
  --rfm_flow_warmup 60 \
  --embedding_key PRAGA_RFM \
  --txt_out_path results/HLN/PRAGA_RFM.txt \
  --vis_out_path results/HLN/PRAGA_RFM.png \
  --save_h5ad \
  --h5ad_out_path results/HLN/PRAGA_RFM.h5ad


python cal_matrics.py --GT_path './Data/HLN/GT_labels.txt' --our_path './results/HLN/PRAGA_RFM.txt' --save_path './results/HLN_metrics.txt'





# python main.py \
#   --epochs 100 \
#   --init_k 14 \
#   --file_fold ./Data/MB/ \
#   --data_type Spatial-epigenome-transcriptome \
#   --n_clusters 14 \
#   --cl_warmup 20 \
#   --cl_stage 20 \
#   --rfm_warmup 40 \
#   --RNA_weight 1 \
#   --ADT_weight 10 \
#   --rfm_lambda_rad 0.0 \
#   --rfm_lambda_ang 0.05 \
#   --rfm_lambda_fm 0.0 \
#   --rfm_flow_warmup 60 \
#   --embedding_key PRAGA_RFM \
#   --save_h5ad \
#   --txt_out_path results/MB/PRAGA_RFM.txt \
#   --vis_out_path results/MB/PRAGA_RFM.png \
#   --h5ad_out_path results/MB/PRAGA_RFM.h5ad



# python cal_matrics.py --GT_path './Data/MB/MB_cluster.txt' --our_path './results/MB/PRAGA_RFM.txt' --save_path './results/MB_metrics.txt'




# python main.py \
#   --init_k 5 \
#   --file_fold ./Data/Simulation/ \
#   --data_type Simulation \
#   --n_clusters 5 \
#   --cl_warmup 20 \
#   --cl_stage 20 \
#   --rfm_lambda_rad 0.0 \
#   --rfm_lambda_ang 0.05 \
#   --rfm_lambda_fm 0.0 \
#   --rfm_warmup 20 \
#   --rfm_flow_warmup 60 \
#   --embedding_key PRAGA_RFM \
#   --txt_out_path results/Sim/PRAGA_RFM.txt \
#   --vis_out_path results/Sim/PRAGA_RFM.png \
#   --save_h5ad \
#   --h5ad_out_path results/Sim/PRAGA_RFM.h5ad


# python cal_matrics.py --GT_path './Data/Simulation/GT.txt' --our_path './results/Sim/PRAGA_RFM.txt' --save_path './results/Sim_metrics.txt'


