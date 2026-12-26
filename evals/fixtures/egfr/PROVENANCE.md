# EGFR fixture provenance

## AlphaFold DB and AlphaMissense

`metadata.json` is the response from the [AlphaFold DB prediction endpoint for P00533](https://alphafold.ebi.ac.uk/api/prediction/P00533).
The exact canonical accession selects AF-P00533-F1 version 6 from the canonical and isoform records.
`prediction.cif`, `pae.json.gz`, and `variants.csv.gz` are the selected record's CIF, PAE and AlphaMissense resources.
The PAE and CSV are gzip-compressed without changing their decoded contents. The fixture retains full residue mapping.
It uses the source data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with attribution to
the [AlphaFold Protein Structure Database](https://alphafold.ebi.ac.uk/entry/P00533) and
[AlphaMissense (Cheng et al., Science 2023)](https://doi.org/10.1126/science.adg7492).

## Experimental docking inputs

`receptor.pdb` contains DBREF and protein coordinate records from [wwPDB 1M17, Stamos et al.](https://doi.org/10.2210/pdb1M17/pdb).
`receptor.pdbqt` is the Meeko 0.9.0 prepared receptor, with alternate location A selected and unresolved residues omitted
using `mk_prepare_receptor.py --default_altloc A -x`. AQ4 (erlotinib) coordinates were extracted and assigned
bond orders using RDKit and the known erlotinib structure. `clash.sdf` is an intentionally invalid geometry fixture
created by removing a terminal methyl and moving an atom onto another atom. It represents a software test case.
The box uses the AQ4 heavy-atom centroid and 20 Å edges. Both pose fixtures use the 1M17 experimental frame.
1M17 archive data is [CC0 1.0](https://www.wwpdb.org/about/usage-policies).

## Activity subset and model

ChEMBL data is from [EMBL-EBI ChEMBL](https://www.ebi.ac.uk/chembl/), ChEMBL_37.
The [activity snapshot query](https://www.ebi.ac.uk/chembl/api/data/activity.json?target_chembl_id=CHEMBL203&standard_type=IC50&standard_relation=%3D&standard_units=nM&assay_type=B&limit=1000&order_by=activity_id)
takes the first 1,000 activity IDs for CHEMBL203 with exact nM IC50 and binding assay type B.
The CSV preserves source activity, molecule and assay IDs and the fields used for filtering. Data with validity comments
or potential duplicates are excluded. Exact measurements are standardized to pIC50, duplicate canonical structures
are represented by their median, and structures with replicate ranges above 2 log units are excluded. All empty
scaffolds share one group. This is a historical sample with heterogeneous assay conditions and assay constructs.
The CSV adaptation and derived model bundle are distributed under
[CC BY-SA 3.0](https://chembl.github.io/chembl-licensing/).

Train with `python -m evals.benchmark_egfr --offline --train-to /tmp/egfr-model.json`.
The pinned model uses XGBoost 3.5.0, RDKit 2026.9.3, Morgan radius 2 and 2,048 bits, seed 42, and split conformal coverage
of 0.90. The bundle includes split membership, fingerprints, preprocessing parameters, calibration width and source
digests. Its digest is pinned in `../egfr_run.json`. Use `SHA256SUMS` to check the frozen input files.
