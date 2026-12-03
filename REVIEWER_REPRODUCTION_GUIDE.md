# Multimodal HTE reproducibility guide — v1.0.1

This release supplies code, immutable protocol records and aggregate results. It does **not** supply linked patient matrices, patient identifiers, individual predictions, model checkpoints or credentials. The corrective lock is the exact historical file (SHA-256 `8226206fd60d134d7b86a5ed2fe0a4d32783099a925a85abbac8d90eccadb5e8`); `corrective/protocol_amendment_01.json` only corrects the oracle-constant description. The historical `v1.0.0` archive remains an immutable provenance reference. The version-specific Zenodo DOI for `v1.0.1` is assigned upon public archival of the corresponding GitHub release; consult the published Zenodo record rather than assuming a DOI before publication.

## 1. Verify the downloaded files without training

Extract the release ZIP into a new directory, then run from its `Multimodal_HTE` root:

```powershell
python VERIFY_RELEASE.py
python VERIFY_MANIFEST.py
python original/REPRODUCE/VERIFY_PACKAGE.py
```

`VERIFY_RELEASE.py` compares the manifest to the exact extracted distributed file set, sizes and SHA-256 values, ignoring only locally generated Python bytecode caches. `VERIFY_DISTRIBUTION_ZIP.py path/to/Multimodal_HTE_GitHub_v1.0.1_READY.zip` checks the downloadable ZIP itself, including CRC and membership. `original/REPRODUCE/VERIFY_PACKAGE.py` compiles source and may create `__pycache__` directories; use a disposable extraction for that check if the extracted tree must remain pristine. These are integrity and source-syntax checks, **not** independent model retraining.

## 2. Reconstruct the private runtime

The source accessions are in `original/00_CONFIG/data_sources.yaml`. The semi-synthetic I-SPY2 covariates require pretreatment RNA metadata from both GSE194040 platform series matrices, RPPA from GSE196093, and the processed GSE194040 gene-level expression supplement named in that YAML file. The original pretraining manifest gate also checks CHER-LOB GSE66305 and baseline TRIO-US B07 GSE130786; GSE130787 is on-treatment and must not enter pretreatment predictors. Obtain these public GEO inputs under their repository terms and keep raw downloads and hashes privately.

Run `python PREPARE_PRIVATE_RUNTIME.py` first. It creates `postreview/source_snapshot` from the distributed original code/configuration/state and creates private `02_DATA/raw`, `02_DATA/processed` and `02_DATA/manifests` directories. It does not download or train anything.

`audit_geo_linkage.py` attempts to download the GEO series matrices into `postreview/source_snapshot/02_DATA/raw/geo_matrix`. If automatic access fails, obtain them manually from the corresponding GEO accession pages and use the filenames expected by the original scripts:

```text
GSE194040-GPL20078_series_matrix.txt.gz
GSE194040-GPL30493_series_matrix.txt.gz
GSE196093_series_matrix.txt.gz
GSE66305_series_matrix.txt.gz
GSE130786_series_matrix.txt.gz
```

The processed expression URL in `data_sources.yaml` is fetched by `download_public_data.py`; `prepare_ispy2_core_data.py` can also fetch it if absent. Before running data preparation, review the source rights and verify the GEO records and linkage:

```powershell
python original/01_CODE/scripts/download_public_data.py --root postreview/source_snapshot
python original/01_CODE/scripts/audit_geo_linkage.py --root postreview/source_snapshot
python original/01_CODE/scripts/review_crossmodal_manifest.py --root postreview/source_snapshot
python original/01_CODE/scripts/prepare_ispy2_core_data.py --root postreview/source_snapshot
```

The third command must create a `PRETRAIN_MANIFEST_REVIEW.json` with `PASS`; the fourth refuses to proceed otherwise. Confirm `postreview/source_snapshot/02_DATA/manifests/CORE_DATA_MANIFEST.json` reports 736 patients and the output SHA-256 before running models. Keep `postreview/source_snapshot/02_DATA/processed/ispy2_core_multimodal.npz` private. The release code intentionally does not redistribute it. The original scripts' pretraining gate and data preparation are data integrity work, not model training.

## 3. Run the correct code only when reproduction is intended

From the extracted root, `RUN_RESUME_PAPER1_PORTABLE.cmd` invokes the post-review resume driver after the private matrix exists. The corrective scripts are under `corrective/code`: `run_clinical_adjustment.py`, `run_nonoracle_tuning.py`, `run_fixed_dgp_splits.py` and `run_resume_neural.py`. They load `corrective/protocol_lock.json` through `corrective_common.py` and resolve the source at `postreview/source_snapshot`. Their `--smoke` flags, where provided, **run a small amount of actual model fitting**; they are not part of the read-only integrity check. Full reruns require their documented dependencies, compute budget, private input matrix and Kaggle access for the neural branch. Preserve all negative outputs and compare hashes and seed keys rather than row order. Never use TEST to choose AOSR or tune a deployable learner.

The release already includes aggregate results and provenance. It records categorical agreement and numerical disagreement separately for independently retrained frozen stages. The historical corrective lock covers its original 12-DGP corrective neural run; the later exploratory 20-fit budget-targeted comparison under `independent_rerun` has a separate manifest and must not be claimed as locked by it. No new training is needed merely to correct this release.
