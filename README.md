---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-1d5ca74e6ee24ae3**

[Dataset website](https://earino.github.io/factory-fmcsa-new-carrier-crash-24m/versions/v-1d5ca74e6ee24ae3/) · [GitHub release](https://github.com/earino/factory-fmcsa-new-carrier-crash-24m/releases/tag/v-1d5ca74e6ee24ae3) · [Hugging Face](https://huggingface.co/datasets/earino/factory-fmcsa-new-carrier-crash-24m/tree/v-1d5ca74e6ee24ae3) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: 7aee73dce729e10995d789348bb124fe97dbf8a1d782f0142d4ae1b8125e5bb5
<!-- /dataset-factory:links -->

# Will a newly added U.S. motor carrier have a federally recordable crash within 24 months?

At the date a new USDOT census record is added, will that carrier have a federally recordable crash reported within the next 24 months?

Derived from Federal Motor Carrier Safety Administration (FMCSA), U.S. Department of Transportation. This is not its official product.

Prediction time: The end of the census ADD_DATE (23:59 UTC), using the initial MCS-150 snapshot, that is the record whose MCS150_DATE equals ADD_DATE. The census file is a current-vintage single record per carrier updated daily, so MCS150_DATE equalling ADD_DATE is a proxy for registration-time values and does not prove that no later silent edit occurred.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.5950191331721225,
    "brier": 0.017847359254281842
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.01790199705913984
  },
  "calendar_identity": {
    "auc": 0.532647984621822,
    "brier": 0.01822965399151318
  }
}
```

## Limitations

- Current-vintage retrospective snapshot: the census is a single latest record; requiring MCS150_DATE = ADD_DATE is a proxy for registration-time values, not proof that no later silent edit occurred.
- ADD_DATE includes reactivation and systematic update, not only first-ever USDOT issuance; prior-crash and prior-revocation filters reduce but do not eliminate re-registrations.
- Crash reporting is state-dependent and can be missing, late, or revised; a 0 means no reported federally recordable crash, not no crash.
- The Crash File can contain multiple rows per crash; label construction must collapse to DOT_NUMBER x window.
- The Census File contains business contact PII such as phone, email, officer names, and street address; only the listed non-PII columns may be ingested or redistributed.
- Data.gov's license field is unknown-license; reliance is on 17 U.S.C. §105 and DOT Order 1351.34, not a publisher licence grant. This is a U.S. public-domain basis, not a worldwide dedication.
- The Crash File is compiled from state and local police reports; structured factual fields are used, but any state narrative content or third-party marks remain outside this release.
- Daily updates mean the extract is not reproducible unless the download date and SHA-256 are pinned.
- Carrier attributes are self-reported on the MCS-150 and may be stale or inaccurate; no causal interpretation is supported.
- Current-vintage snapshot: the Company Census File holds one latest record per USDOT number, so requiring MCS150_DATE to equal ADD_DATE is a proxy for registration-time values and cannot prove that no later silent edit occurred.
- ADD_DATE records creation, reactivation or systematic update, so a share of rows are re-registrations rather than first-ever USDOT issuance; the prior-crash and prior-revocation filters reduce but do not remove this.
- Crash reporting is state-dependent and can be missing, late or revised; a 0 label means no federally recordable crash was reported in the window, not that no crash occurred.
- The Crash File can hold several rows for one crash; labels are collapsed to one value per USDOT number.
- FEDERAL_RECORDABLE values other than Y score 0 because the frozen target rule says otherwise; blank flag counts inside scored windows are reported in the returned checks rather than silently treated as evidence.
- No publisher reporting period or release lag exists for either dataset, so timing observations are empty and label availability before each scored row is unverified.
- No label-derived rate or history feature is shipped, so no training, matured holdout or scored eval label enters any feature column.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
