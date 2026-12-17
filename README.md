# V17: a whole-brain spiking model of the larval zebrafish visual–motor system

V17 is a spiking network of **70,356 neurons** built on the Fish1 larval zebrafish connectome, trained so that its simulated calcium activity matches whole-brain recordings during visual stimulation.

Status: research release. The numbers below come from the files in this folder.

## What the model is

| Part | Content |
|---|---|
| Wiring | Fish1 connectome neurons and soma-resolved connections, plus distance-rule supplementary connections (`data/omr_loop/sc2_f50_G5WK.npz`, 897,318 edges). Region labels from mapZebrain. |
| Neurons | Leaky integrate-and-fire with an adaptive threshold (ALIF) and Tsodyks–Markram synapses. Custom CUDA kernels (`scripts/omr_loop/lif_cuda_*.cu`), 5 ms simulation bins. |
| Visual input | 11,573 retinal-recipient neurons in 14 groups (tectum and AF4–AF9, each eye). For stimulus *s*, group *g* receives `I = c_E · A[s,g] · v_s(t)`, where `A` is learned and `v_s` is a fixed smoothed box. |
| Readout | GCaMP model (fixed constants) and mapping to 664 brain parcels. |
| Retina (experimental) | Retina v3: cones → horizontal → bipolar → direction / looming → 7 RGC types. It is trained to reproduce V17's AF input (`scripts/warp/retina_w.py`, `retina_to_v17.py`). It reproduces that input only to r ≈ 0.6. |

## Training data

- WARP whole-brain calcium imaging (Marquez-Legorreta et al. 2026): 8 visual stimuli × 10 trials at 2 Hz, plus resting activity.
- Trained on fish MF59 and MF63 (mean). Fish **MF71 is held out** and used only for testing.
- Training targets: 664 parcels × 14 frames per stimulus, the fraction of up- and down-going cells, and resting functional connectivity.
- Behaviour, one-eye stimuli and lesions were **not** used in training.

## Results (held-out fish MF71)

| Comparison | Median r over stimuli |
|---|---|
| Two real fish averaged → MF71 (ceiling) | 0.684 |
| **V17 → MF71** | **0.685** |
| One real fish → MF71 | 0.616 |
| Region-level linear model (MOU) | 0.527 |
| V17 driven by the trained retina | 0.609 |

Not yet at ceiling:

| Measure | V17 | Ceiling or criterion |
|---|---|---|
| Resting FC | 0.38 | 0.53 |
| Per-stimulus FC | 0.13 | 0.22 |
| Per-stimulus "down" pattern | 0.75 | pre-registered 0.80 |

### Optomotor (OMR) tests

These are predictions; none of them were used in training. Command neurons: 684.

| Test | Real | V17 | Pass |
|---|---|---|---|
| Swim vigor across 8 stimuli vs WARP behaviour | fish–fish r 0.72–0.91 | r 0.96, Forward highest | yes |
| Turn toward the direction of flow | — | 6/6 seeds | yes |
| Pretectum silenced → OMR turn lost (Kubo 2014) | lost | −71 % | yes |
| Retinal input to tectum removed → OMR kept (Roeser & Baier 2003) | kept | 124 % | yes |
| Left–right pretectal connections cut → outward response lost (Naumann 2016) | lost | no effect | **no** |
| One-eye inward / outward turn (Naumann 2016) | 0.55–0.95 / 0.15–0.55 | 1.05 / 0.00 | **no** |

Known limitations:
- The left and right pretectum barely interact.
- Most pretectal neurons code "motion in one eye" rather than direction.
- About 20 % of the learned input `A` is left–right asymmetric.

## Quick start

Requirements: Linux with an NVIDIA GPU (about 8 GB is enough for evaluation). Set up conda with `environment.yml`.

```bash
conda env create -f environment.yml && conda activate v17
bash run_eval_v17.sh          # MF71 test; expected median r = 0.685, mean rate ≈ 10 Hz
bash run_omr_tests.sh box     # OMR tests 1–5 with V17's own input
bash run_omr_tests.sh a88W    # same tests with the trained retina in front (experimental)
```

The CUDA kernels compile on the first run, which takes a few minutes. All model settings are in `config/v17.env`.

## Layout

| Path | Content |
|---|---|
| `scripts/omr_loop/` | Brain model, CUDA kernels, body/spinal coupling |
| `scripts/warp/` | Evaluation (`snn_curves_ret.py`), training (`snn_joint10.py`), OMR tests, retina training |
| `scripts/visual_bptt/` | Retina v3 equations |
| `scripts/swim/` | Spinal network and body model (C++) |
| `data/` | Wiring, gains, stimulus-input parameters, GCaMP constants, parcel map |
| `work/warp/s3/` | V17 weights (`A87V17_it150.pt`) and reference state (`S3D_it125.pt`) |
| `work/warp/retina_v17/` | Trained retina (`a88W.pt`) |
| `work/warp/targets_*.npz` | Comparison targets derived from WARP |
| `docs/` | Plan for connecting the tail and body |

## Licences and data sources

- Code: MIT (`LICENSE`). Spinal-network code adapted from Bui-lab/Code: MIT (`third_party/`).
- Trained parameters: CC BY 4.0. Files derived from third-party data keep the source terms. Full table: [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md).
- Sources: Fish1 connectome (Petkova, Januszewski et al. 2025), WARP calcium imaging (Marquez-Legorreta et al. 2026), mapZebrain (Kunst et al. 2019), spinal network (Roussel et al. 2021), body measurements (Scholz et al. 2025; Morgridge FabLab model).
- No data licence is stated for Fish1, WARP data, mapZebrain or the Morgridge model. Only derived values are shipped (cell positions and edges, population averages, labels, body profiles). Check the source terms before reuse beyond research.

## Citation

Please cite the source papers listed in [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) together with this repository.
