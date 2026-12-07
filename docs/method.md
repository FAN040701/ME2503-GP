# Method definition

## Task and input contract

Each example is a visible instance of one of 30 known T-LESS industrial parts. A calibrated PrimeSense depth image and ground-truth visible-instance mask provide the observed XYZ points. The class label is the object ID, with labels 0–29 inside the implementation. The network performs closed-set classification.

Let `P` be the valid observed surface, `S_K(P)` its selected `K` points, and `f` the classifier. We evaluate `f(S_K(P))` for `K ∈ {32, 64, 128}`. The optimization objective is cross-entropy; the evaluation objective is accuracy at a specified point budget. Input size and classification accuracy are reported together.

The selector operates on at most 2,048 valid observed points, after which the classifier receives only the selected `K × 3` coordinates. Features and normal estimates use these retained coordinates. Ground-truth masks define the input crop; RGB, object pose, CAD models and supplied normals are outside the classifier input. One coordinate unit is 100 mm. The classifier subtracts the centroid of the retained points while preserving physical scale.

## Geometry descriptor

For a centered selected point `p_i`, a neighbor `p_j` and the selected centroid `o=0`, the first edge descriptor contains:

| Features | Dimension | Definition |
|---|---:|---|
| Triangle side lengths | 3 | `||p_i||`, `||p_j||`, `||p_j-p_i||` |
| Triangle angle cosines | 3 | Angles at `o`, `p_i` and `p_j` |
| Unsigned normal relations | 3 | `|n_i·n_j|`, `|n_i·u_ij|`, `|n_j·u_ij|` |

Here `u_ij = (p_j-p_i)/||p_j-p_i||`. Normals are the minimum-eigenvalue PCA direction of each retained point and its 12 nearest retained neighbors. Absolute dot products remove the arbitrary sign of PCA normals. The geometric scalars are invariant to a common rigid rotation in exact arithmetic. Lengths retain physical size and proportions; normal relations encode local surface orientation.

The compact model uses a static 16-neighbor graph excluding self. Three EdgeConv blocks have widths 32, 64 and 128. Concatenated features are fused to 256 channels; global max and mean pooling feed a 256 → 128 → 30 head with dropout 0.2. Geometry replaces the first block's XYZ edge features. Later blocks use learned center and neighbor-difference features.

## Coverage-cell augmentation

Start from an ordered pool of 512 CC-filtered FPS points. The first `K` points are anchors. Assign every pool point to its nearest anchor, producing `K` Voronoi cells. During training, select one actual observed point uniformly from each cell. Every training example therefore has exactly `K` points and covers all anchor regions. At validation and test time, use the fixed first `K` FPS points.

Both training recipes apply a uniformly sampled SO(3) rotation and isotropic Gaussian jitter whose per-example standard deviation is drawn uniformly from 0 to 1 mm. `noise` uses fixed FPS representatives; `cell_noise` adds coverage-cell representative sampling.

## Architecture controls

- `xyz_local`: compact EdgeConv with six XYZ edge features; 247,454 parameters.
- `tri_local`: six triangle features in the same compact backbone.
- `ppf_local`: three triangle lengths plus three normal relations.
- `tri_ppf_local`: all nine geometry features; 247,550 parameters.
- `pointnet_full`: PointNet with the 3D input and 64D feature T-Nets, including the 0.001 feature-transform penalty.
- `pointnet2_knn`: PointNet++ SSG widths with `N/2` then `N/8` FPS anchors and kNN neighborhoods of 32 and 64, capped at available points. This sparse-input adaptation uses physically scaled coordinates.
- `dgcnn_xyz`: full-width dynamic EdgeConv, k=20 including self, block widths 64/64/128/256, 1,024-channel fusion, 512/256 classifier and dropout 0.5.
- `dgcnn_tri_ppf`: the same full-width DGCNN with nine first-block geometric features; 192 additional parameters.

The public factory exposes these eight configurations. Hyperparameters, splits and training schedule are shared across the neural comparisons. References and source notices appear in the repository README.
