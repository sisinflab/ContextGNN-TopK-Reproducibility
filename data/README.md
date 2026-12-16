# Dataset provenance

The recommendation datasets were obtained from [Rel-DeepLearning-RecSys](https://github.com/danielemalitesta/Rel-DeepLearning-RecSys/tree/recsys), which follows the standard train-test splits adopted in [Graph-RSs-Reproducibility](https://github.com/sisinflab/Graph-RSs-Reproducibility#datasets).

The original benchmark sources are listed below, consistently with the experimental protocol described in our paper.

| Dataset | Directory | Source |
| --- | --- | --- |
| Amazon-Book | `amazon-book` | [NGCF](https://github.com/xiangwang1223/neural_graph_collaborative_filtering/tree/master/Data/amazon-book) |
| Yelp2018 | `yelp-2018` | [LightGCN](https://github.com/kuandeng/LightGCN/tree/master/Data/yelp2018) |
| Gowalla | `gowalla` | [NGCF](https://github.com/xiangwang1223/neural_graph_collaborative_filtering/tree/master/Data/gowalla) |

The processed files used in our experiments are already included. See the [data preparation instructions](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/blob/main/README.md#2-prepare-the-data-for-elliot-and-relbench) for the preprocessing and validation-splitting procedure.

The software licenses in this repository do not license these third-party datasets. Consult the original sources and applicable terms before using or redistributing the data.