# Licences and data sources

Terms were checked in December 2026. Where a source states no licence, this is noted below. **Check the source terms yourself before any reuse beyond research.**

## Licences in this repository

| Part | Licence |
|---|---|
| Source code (`scripts/`, `*.sh`, `config/`) | MIT (`LICENSE`) |
| Code adapted from Bui-lab/Code (spinal network, `scripts/swim/`, `scripts/omr_loop/lif_big.py`) | MIT, © 2020 Bui-lab (`third_party/LICENSE_Bui-lab_Code_MIT`) |
| Our trained parameters (`work/warp/s3/*.pt`, `work/warp/retina_v17/*`) and documentation | CC BY 4.0, provided that you also follow the terms of the sources they were trained on (see below) |
| Files derived from third-party data (wiring, region labels, WARP targets, body geometry) | Remain under the source terms below. They are **not** relicensed by this repository. |

## Sources

| Source | What we use and ship | Source terms as found |
|---|---|---|
| **Fish1 connectome**: Petkova, Januszewski, et al. (2025), *A connectomic resource for neural cataloguing and circuit dissection of the larval zebrafish brain*, bioRxiv, doi:10.1101/2025.06.10.658982 | Soma positions, soma-resolved connections and predicted E/I. These are the 70,356 cells and edges in `data/omr_loop/sc2_f50_G5WK.npz`, plus derived groups and parcels. The EM data itself is not shipped. | The data policy (fish1-release.storage.googleapis.com/data_policy.html) describes open access and requires that "any work utilizing this resource must cite the primary resource paper". It states no data licence. The preprint text is CC BY-NC 4.0. |
| **WARP**: Marquez-Legorreta, Fleishman, Hesselink, et al. (2026), *Whole-Brain Co-Mapping of Gene Expression and Neuronal Activity at Cellular Resolution in Behaving Zebrafish*, preprint, doi:10.64898/2026.02.07.704095 | Population averages only: the region × side × cell type × stimulus response curves and functional connectivity in `work/warp/targets_*.npz`, `cell_ceiling.npz` and `mou/`. No cell-level recordings are shipped. | Data are deposited on figshare (shared link, figshare.com/s/d1d19b105c4f74865c32). We could not read a data licence there. The authors' code (github.com/Zebrafish-WARP/WARP) is BSD-3-Clause. The preprint is CC BY 4.0. |
| **mapZebrain**: Kunst, Laurell, Mokayes, et al. (2019), *A Cellular-Resolution Atlas of the Larval Zebrafish Brain*, Neuron, doi:10.1016/j.neuron.2019.04.034 | Region labels for Fish1 cells and single-neuron tracing endpoints. The tracings are used to add long-range edges ("K" in G5WK). These appear only as labels and edges inside the wiring file. | We found no licence statement on mapzebrain.org. The article is under the Elsevier user licence. |
| **Roussel et al. (2021)**, *Modeling spinal locomotor circuits for movements in developing zebrafish*, eLife 10:e67453, doi:10.7554/eLife.67453 | The 150-cell spinal network (`figures/_build/roussel_monet_net.npz`), converted from github.com/Bui-lab/Code | Code: MIT. Article: CC BY 4.0. |
| **Scholz et al. (2025)**, *Datasets of zebrafish larvae poses – annotated frames and videos*, The University of Melbourne, doi:10.26188/29276009.v1 | Body measurements for fish 100 and fish 53 (`data/behavior_datasets/.../individual_geometry.json`) | CC BY 4.0 |
| **Morgridge Institute FabLab**, *Zebrafish Model (2–3 days post-fertilization)*, STL file | Body width and height profiles only (`data/omr_loop/mesh_geometry_v3.json`). The mesh is not shipped. | We found no licence statement. |

## Not shipped

These sources were used during development but are not part of this repository: the EM images and raw synapse tables, WARP cell-level calcium and electrophysiology, the mapZebrain image stacks, and the Morgridge mesh.

## How to cite

If you use this model, please cite the Fish1, WARP, mapZebrain and Roussel et al. papers above, as well as this repository.
