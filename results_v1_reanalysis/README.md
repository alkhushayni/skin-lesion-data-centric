# Re-analysis of the v1 results (CPU only, no training)

The tables in this folder are computed from the prediction files of the v1 run, the run the published
manuscript reports. No model was trained and no prediction was changed: `v1_reanalysis.py` only reads the
v1 files and passes them to the statistics of `stats.py`. The predictions and images are not in the
repository.

## Inputs

| Input | Source |
|---|---|
| v1 results (`results/main`, `results/sens`) | Kaggle notebook output `subohalkhushayni/notebookaa56a84f0c` (`results.zip`). The 568 files are the result files of the Kaggle dataset `subohalkhushayni/skin-lesion-stage-a-results` (same names and sizes). |
| image-id lists of the v1 image caches, copy of the v1 code | the same Kaggle dataset (`cache/*/images_224_ids.json`, `code/`). The code copy equals commit `ad9c68e`; the two later v1 commits changed `analyze.py` only. |
| `ISIC_2019_Training_GroundTruth.csv`, `ISIC_2019_Training_Metadata.csv` | Kaggle dataset `andrewmvd/isic-2019` |
| `HAM10000_metadata.csv` | Kaggle dataset `kmader/skin-cancer-mnist-ham10000` |
| `published_table_v1_notebook.csv` | the table printed by the v1 external-comparison script (`ext.py`, saved in the Kaggle notebook `subohalkhushayni/notebookd5a1e57f88`), 4 decimals |

```
python v1_reanalysis.py --results <v1>/results/main --sens <v1>/results/sens --cache <dataset>/cache \
    --isic-gt ISIC_2019_Training_GroundTruth.csv --isic-meta ISIC_2019_Training_Metadata.csv \
    --ham-meta HAM10000_metadata.csv --out results_v1_reanalysis --bootstrap 2000 --jobs 10
```

Every bootstrap test has its own fixed seed; `--jobs` changes the run time only (about 4 minutes with 10
processes).

## Definitions (those of v1, unchanged)

- External prediction of a condition: mean class probabilities of its 5 fold models; class = arg-max.
- Comparison: condition minus reference, on the same images. Families: `ext_full` (class-weighted loss,
  focal loss, oversampling, diffusion vs baseline; 5 architectures; 20 comparisons) and `ext_budget`
  (7 pairs; ResNet-50 and EfficientNet-B0; 14 comparisons). The files hold 34 comparisons in total.
- Bootstrap: 2000 resamples of whole clusters, 95 % percentile interval, two-sided p (not below 1/2000).
- Holm within a family, over the comparisons of that family.
- `significant`: Holm-adjusted bootstrap p < 0.05 and an interval that excludes 0. `direction`: `gain`,
  `loss` or `ns`.
- Exact McNemar test on correct/incorrect arg-max predictions, Holm within the family
  (`mcnemar_significant`).

## Files

| File | Content |
|---|---|
| `inventory.csv` | one row per run (`tree` = `main` or a sensitivity setting): fold, model, condition, size of the test fold, rows of `ext_isic2019` and `ext_ph2`. An `.npz` holds `probs`, `y`, `image_id`, `lesion_id` of the HAM10000 test fold and the external probabilities; it holds no external image ids (their order is `external_isic2019.csv` / `external_ph2.csv` of the results). |
| `row_reconstruction_checks.csv` | the checks that tie every prediction row to one image (all passed): internal ids against `folds.csv`, `splits/` and `HAM10000_metadata.csv`; the external row order against the list rebuilt from the public ISIC 2019 ground truth with the v1 rule, against the image-id list of the v1 image cache, and against the metrics stored with each run (recomputed from the saved probabilities: difference 0 in 205 of 205 runs). |
| `gate.csv` | the published values against the same values from the files (all match). |
| `gate_internal_comparisons.csv` | the 34 internal comparisons of the v1 analysis (`analysis/comparisons.csv`) against the files: delta macro-F1, n01, n10 (34 of 34 match). |
| `published_table_v1_notebook.csv` | input, see above. |
| `published_table_check.csv` | each row of that table against this re-analysis, with the same seed, once with lesion clusters and once with image clusters. Point values: 34 of 34. Interval and bootstrap p: 34 of 34 with lesion clusters, 0 of 34 with image clusters. |
| `isic2019_sites.csv` | images, lesions, bootstrap clusters and class counts of the external ISIC 2019 set and of its two sites. |
| `isic2019_comparisons.csv` | every comparison under every analysis, long form. Columns `site` (all, BCN, MSK), `adjustment` (raw, em, oracle), `bootstrap` (image, lesion), then the output of `stats.paired_test` (`delta`, `lo`, `hi`, `p_boot`, `n01`, `n10`, `p_mcnemar`, `n_clusters`, `lesion_id_coverage`, ...), the Holm-adjusted p-values, `significant`, `direction`. |
| `isic2019_summary.csv` | number of comparisons that are significant (gain / loss) per analysis and family. |
| `isic2019_by_comparison.csv` | one row per comparison, the delta, interval, Holm p and direction of each analysis side by side. |
| `isic2019_prior_shift.csv` | macro-F1 of every model and condition on the whole set and per site: raw, after EM, after the oracle correction; EM iterations and convergence. |
| `isic2019_priors.csv` | the class priors behind it: source prior, EM estimate, true frequency. |
| `ph2_comparisons.csv`, `ph2_summary.csv` | PH2, melanoma AUC of the fold-ensemble, the same 34 comparisons. |

## Analyses

**Bootstrap unit (ISIC 2019).** `lesion_id` comes from `ISIC_2019_Training_Metadata.csv`. Of the 14,885
external images, 12,801 have a `lesion_id` (4,255 lesions, up to 31 images per lesion) and 2,084 have none;
those 2,084 are resampled as single images. That gives 6,339 bootstrap clusters. `bootstrap = image`
resamples the 14,885 images one by one.

**Prior shift.** `raw`: the probabilities as predicted. `em`: prior adaptation by EM (Saerens et al.,
2002) on the unlabelled external images. `oracle`: the same correction with the true class frequencies of
the external images (it uses the labels). Source prior of a condition, as in `stats.py`: the mean class
probability of its pooled out-of-fold predictions on HAM10000. The priors are estimated once per set or
site and held fixed in the bootstrap. EM converged for every condition.

**Sites.** `external.isic2019_site` (the analysis-v2 code): the prefix of `lesion_id` (BCN_, MSK), and for
an image without `lesion_id` the image name. BCN: 11,982 images, all 7 classes. MSK: 2,903 images with the
classes bkl, mel and nv only; macro-F1 of MSK is the mean over these 3 classes. No image is left without a
site. EM and oracle are estimated within the site.

**PH2.** 200 images, melanoma vs nevus, statistic = melanoma AUC from p(mel) (`stats.paired_test` with
`metric="mel_auc"`), bootstrap by image, Holm within the two v1 families.

## Counts (of 34 comparisons; ext_full 20 + ext_budget 14)

| ISIC 2019 analysis | significant | gains | losses |
|---|---|---|---|
| table of the v1 notebook | 18 | 16 | 2 |
| image-level bootstrap, raw | 21 | 18 | 3 |
| lesion-level bootstrap, raw | 18 | 16 | 2 |
| lesion-level, after EM prior adaptation | 19 | 9 | 10 |
| lesion-level, after oracle correction | 9 | 4 | 5 |
| BCN, raw | 17 | 15 | 2 |
| BCN, after EM | 18 | 8 | 10 |
| MSK, raw | 19 | 15 | 4 |
| MSK, after EM | 28 | 15 | 13 |

Of the 16 significant gains of the v1 table, after EM prior adaptation 5 are still significant gains, 10
are not significant and 1 is a significant loss.

Macro-F1, mean over the 41 model x condition pairs: whole set 0.361 raw, 0.281 after EM, 0.391 after the
oracle correction; BCN 0.367 / 0.275 / 0.406; MSK 0.473 / 0.391 / 0.526. EM lowered macro-F1 for 40 of
the 41 pairs on the whole set and for all 41 at each site.

PH2: 8 of 34 comparisons are significant, all 8 are losses in melanoma AUC and all are in `ext_full`
(0 of 14 in `ext_budget`).

## Notes

- The table of the v1 notebook was already computed with lesion clusters: the notebook found
  `ISIC_2019_Training_Metadata.csv` (it printed "external images: 14885 | lesions: 6339"), and its
  intervals and p-values are reproduced exactly with lesion clusters and not with image clusters. The row
  "lesion-level bootstrap, raw" is therefore identical to it.
- The two v1 families hold 34 external comparisons in the files and in the v1 notebook table, not 32.
