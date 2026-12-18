# scMGFGRN

Multi-modal biological and sequence information fusion for gene regulatory network inference from single-cell transcriptomics
## Overview

scMGFGRN is a deep learning framework for reconstructing Gene Regulatory Networks (GRNs) from single-cell RNA sequencing (scRNA-seq) data and multi-soure biological knowledge fusion.

Unlike conventional GRN inference methods that rely solely on transcriptomic information, scMGFGRN integrates:

* Single-cell transcriptomic profiles
* Gene Ontology (GO) hierarchical relationships 
* gene sequence 
* Pseudotime information

through a multi-source feature fusion architecture.

The framework combines:

* Denoising Autoencoder (DAE)
* Graph attention netowrk(GAT)
* pretrained DNABERT-2
* Bidirectional Gated Recurrent Unit (Bi-GRU)
* Gated Multi-Head Attention (Gated MHA)

to extract robust regulatory representations and accurately predict transcription factor (TF)–target gene interactions.

## Benchmark Datasets

The framework was evaluated on seven widely used scRNA-seq datasets:

| Species | Datasets |
|----------|----------|
| Human | hESC, hHep |
| Mouse | mESC, mDC, mHSC-E, mESC, mHSC-GM |

Ground-truth networks include:

* STRING
* Non-specific ChIP-seq
* Cell-type-specific ChIP-seq
* LOF/GOF

## Installation

```bash
git clone https://github.com/zhanglab57/scMGFGRN.git

#Make sure those packages are installed before reproducing the code
numpy
scipy
torch
pytorch-lightning
scikit-learn
pandas
tensorboardX
pytorchtools
torch-geometric
torchvision
```
We have provided the full dataset on the STRING ground truth network, users can run the code without any preprocessing. For Non-specific  ChIP-seq、Cell-type-specific ChIP-seq、LOF/GOF, The final input GO ID gene annotation mapping file mESC_BP_GO_mapped.csv for the three Gene Ontology (GO) categories (GO:BP, GO:MF, and GO:CC) are omitted from this repository due to their large size. Users can regenerate these matrices using the provided preprocessing.ipynb notebook,  mESC_BP_GO_mapped.csv and go.obo file are necessary input to the GO GAT for GO hierarchical feature extraction. Besides, we provide the tutorial for detailed GO graph data preparation, GAT module training and testing code using only GO hierarchy feature for GRN prediction, which is archived on GO_GRN_tutorial fold. 


### Training and testing the scMGFGRN on seven benchmarking scRNAseq

```bash
python main.py --Network STRING_Dataset --scData mESC --TFs TFs+500
```

Project Homepage:

https://github.com/zhanglab57/scMGFGRN

---
