# Third-party notices

## PointNet / PointNet++

`me2503_gp/vendor/pointnet_cls.py` and `pointnet_utils.py` are adapted from [yanx27/Pointnet_Pointnet2_pytorch](https://github.com/yanx27/Pointnet_Pointnet2_pytorch). The upstream MIT license is retained in `me2503_gp/vendor/POINTNET_MIT_LICENSE.txt`. Adaptations use package-relative imports and allocate identity tensors on the input tensor's device. The wrapper centers selected coordinates, uses 30 outputs and retains both T-Nets and the feature-transform regularizer.

The PointNet++ control follows the SSG MLP widths from that implementation and uses the sparse-input kNN grouping adaptation described in `docs/method.md`.

## DGCNN

The dynamic graph architecture follows [WangYueFt/dgcnn](https://github.com/WangYueFt/dgcnn). The upstream MIT notice is retained in `licenses/DGCNN_MIT_LICENSE.txt`. Our implementation uses 30 classes, selected-point centering and the shared training protocol; the geometry variant modifies the first edge descriptor.

## T-LESS

T-LESS: Hodaň, Haluza, Obdržálek, Matas, Lourakis and Zabulis, *T-LESS: An RGB-D Dataset for 6D Pose Estimation of Texture-less Objects*, WACV 2017. Source: [BOP T-LESS](https://bop.felk.cvut.cz/datasets/#T-LESS), [Hugging Face BOP distribution](https://huggingface.co/datasets/bop-benchmark/tless), revision `5fd309a04476a842d93abfb584fba9ee7caecdf1`.

The distribution is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Bundled ground-truth labels and instance identity fields in prediction archives are derived from that distribution under the same attribution. Transformations include the eligibility filtering and split construction specified in `docs/data.md`. Full source archives and point clouds are downloaded and generated locally.

## Geometric feature references

The descriptors build on triangle-based invariant geometry and point-pair normal relations, including [Triangle-Net](https://arxiv.org/abs/2003.00856) and [PPFNet](https://arxiv.org/abs/1802.02669). These papers inform the feature design; the local modules implement the project configuration documented here.
