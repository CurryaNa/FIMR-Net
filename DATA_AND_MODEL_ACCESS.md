# Controlled access to the FIMR-Net study artifacts

This repository distributes source, configurations and commands. Treat the pathology images, YOLO labels, patient membership and outcomes, row-level predictions, manual gland counts and study checkpoints as controlled artifacts pending institutional approval. The clinical patient allocation reported in the manuscript is 136 training, 39 internal validation and 52 independent external test patients.

1. Send the request privately to the corresponding author using the correspondence details in the manuscript. During blinded review, submit the request through the journal editor and ask for a private artifact-access channel. Use the subject “FIMR-Net controlled reproducibility request”. Include affiliation, lead investigator, intended experiments, a list of required artifacts, authorized users, and a storage, retention and deletion plan.
2. The corresponding author should route the request to the dataset custodian and relevant institutional reviewers. The custodian should confirm the scope of permitted reuse and any ethics or data-use agreements required before access is granted.
3. After approval, the custodian should issue individual, time-limited access to an approved secure transfer area or controlled analysis workspace. Ask for a receipt listing artifact versions, expected SHA-256 hashes, cohort roles and permitted exports. Verify the files before running the commands in [the reproduction guide](docs/reproducibility.md).
4. Keep patient data, original identifiers and intermediate patient-level outputs in the approved workspace. Report mismatches using aggregate counts or approved pseudonyms. Follow the agreement for retention, deletion and any export of results.

These are the proposed handoff steps. The corresponding author and custodian must confirm the operational contact, review authority and transfer channel before a public release promises access. Please keep requests with patient details off public GitHub issues.

## Artifact checklist for the custodian

| Bundle | Expected content |
| --- | --- |
| Model | Study `best.pt` and the approved initialization weights, with hashes from [the checkpoint register](checkpoints/README.md) |
| Clinical cohort allocation | `clinical_patient_membership.csv` with `clinical_cohort,patient_id,outcome`, covering the manuscript's 136 training, 39 internal validation and 52 external test patients, if release is approved |
| Analysis inputs | `internal_cohort.csv` with `patient_id,true_label`; `external_cohort.csv` with `patient_id,true_label,human_positive,human_negative`. Labels are P (HGAIM) and N (LGAIM). |
| Images and labels | Approved exact archived tiles for detector train/validation/test, patient development, external testing and each quality condition. Include YOLO annotations and split lists where applicable. |
| Replay outputs | Archived patient and detection CSVs, quality-condition summaries and baseline prediction exports for the experiments being requested |

For an approved rename of IDs, apply the same mapping to filenames, split lists, labels and all prediction tables. Keep the identity crosswalk with the custodian.
