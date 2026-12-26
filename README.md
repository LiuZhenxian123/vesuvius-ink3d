# Local 3D ink scores from raw micro-CT

A CPU baseline for the [2027 Vesuvius Challenge 3D Ink Detection Prize](https://scrollprize.org/prizes#3d-ink-detection-prize). Each prediction uses only the current 128³ or smaller cube. There is no segmentation, mesh, global intensity estimate, position feature, pretraining or per-scroll adaptation. A logistic model scores candidate ink voxels using 20 local contrast and shape measurements. The weights and settings stay fixed for every evaluation volume.

**Evidence so far.** The classifier separates some annotated ink and background points on PHercParis4. Cross-scroll readability is unknown. No text, discovery or prize threshold is claimed.

## Run inference

Python 3.11 and a CPU are sufficient. Install the pinned dependencies in a clean virtual environment. The repository contains the fitted weights.

```sh
python -m pip install -r requirements.txt
python test_inference.py
# Example for the original 9.362 µm scan of PHerc0125. Supply local paths.
python volume.py scan.zarr/0 ink.zarr --um 9.362
python volume.py scan.zarr/0 ink-range.zarr --um 9.362 --start 15000 --stop 15200
# A single crop or a larger array is also supported.
python volume.py raw.npy ink.npy --um 9.362
```

Input is a 3D Z,Y,X array in NPY or Zarr v2 format. Use the original near-9 µm isotropic reconstruction and supply its physical pitch in micrometres. Pitch only checks the physical crop limit. Use a new output path. Z ranges are zero-based, start inclusive, stop exclusive, in the original volume. The region selects output voxels. Input cubes may straddle its boundary to match a full run. The output is float32 in the same axis order, with the requested starting z at output index zero. Higher scores indicate more ink-like contrast. Treat these as relative scores since the training sample is enriched for ink. A Zarr output stores the offset and pitch as attributes.

The stride is 108, with a 10-voxel halo on each side of an interior core. Boundary cubes shift into the scan. Each output voxel takes one prediction. No neighbor scores enter a crop. A 128-wide cube spans 1.198336 mm at 9.362 µm. Uniform input cubes are assigned zero. The script streams tiles and writes them incrementally. For large scans, benchmark a short range first and allow space for four bytes per output voxel before compression. The reference is single-process. Distinct ranges can be written to distinct targets.

## Training data and reproduction

The **only** training scan is [PHercParis4](https://scrollprize.org/data_browser/PHercParis4), volume 20260411134726, masked 2.400 µm acquisition, pyramid level 2 at 9.6 µm. It is outside the 13 evaluation scrolls. [The manifest](results/blocks.csv) lists **every** training cube, including its public download URL, SHA-256, sample counts and starting Z,Y,X indices. Each interval is [start, start + 128) in level 2, equivalent to [4 × start, 4 × start + 512) in the original grid. No evaluation volume contributed samples, statistics, pseudo-labels, features for training, or weights.

Use the [official PHercParis4 point annotations](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_paris4_3d_4.8um_gambiarra) ([JSON](https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_paris4_3d_4.8um_gambiarra/paris4_ink_scribbles.vc3d.json)). The source contains 9,627 level-0 XYZ clicks and scribble locations. We take the nearest level-2 centre using round((p + 0.5)/4 − 0.5), reverse the axes and exclude a 10-voxel band around each chunk boundary. We retain chunks with at least four interior annotations of each class before merging. Twenty qualify. Duplicate voxels merge, conflicting labels are excluded. This gives 1,016 labeled voxels, 466 positive. Source bytes stay out of this repository. Collection checks both the annotation digest and CT manifest.

```sh
python collect.py
python train.py
python test_inference.py
# Optional. Only run after fitting. This downloads two independent inference inputs.
python transfer.py
```

Collection downloads about 40 MiB of raw CT plus the annotations. Training regenerates the weights, manifest and a local predictions CSV. It computes a crop z-score, then the Gaussian mean, local deviation, standardized residual, gradient magnitude and scale-normalized Laplacian at each of three scales (0.8, 1.6 and 3.2 voxels). Four further channels measure the gaps to minimum and maximum in 3³ and 7³ neighborhoods. The model uses L2 regularization (C = 0.4), balanced class weights and inverse square root group-size weighting.

## Development checks

Touching chunks form connected groups. For each of 19 groups, one model was fitted without that group. A stricter second test withholds one of four Z bands at a time (chunk cut points 80, 100 and 120), excluding any training chunk within two chunk indices in Z of a held-out chunk. Metrics use only held-out predictions except for the intensity baseline, which needs no fit. The released weights are refitted on all 20 chunks.

| Score | Pooled ROC AUC | Average precision | Mean of 20 within-cube AUCs |
| --- | ---: | ---: | ---: |
| Crop-normalized intensity | 0.78629 | 0.72757 | 0.76517 |
| Leave one spatial group out | 0.90070 | 0.88508 | 0.82704 |
| Hold out depth bands with a gap | 0.86604 | 0.84067 | 0.79695 |

These are small, selected, spatially correlated examples from one scroll. Annotation density, local background and scanning conditions may differ greatly elsewhere. Neither the point metrics nor the synthetic tiling checks measure legibility, selectivity for a particular sheet or continuity along a line.

[Two smoke tests](results/transfer.csv) apply the same weights to one 128³ cube each in the upper Z third of PHerc0125 (20250821151825) and PHerc0211 (20250821151803). The checks cover array formats, finiteness, score bounds and variation only. They use no reference labels. No results from either scan feed training.

## Credits and licensing

* Original source code and documentation are under [MIT](LICENSE). OpenAI Codex assisted with method development, implementation, experiments and writing for this individual entry.
* The fitted parameters in [weights.npz](results/weights.npz) and aggregate measurements are released by LiuZhenxian123 under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), subject to applicable source terms.
* Credit to the Vesuvius Challenge, Scroll Prize and the custodians and acquisition teams of the referenced scans. Their [data terms](https://scrollprize.org/data_browser/PHercParis4) remain in effect, including the temporary scholarly publication reservation through 25 June 2027 and the conditions for its expiry. The [scribble authors' data release](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_paris4_3d_4.8um_gambiarra) uses MIT. This is a technical competition entry. No scans, source annotations or transcriptions are redistributed.
