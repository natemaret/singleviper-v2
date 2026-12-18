# Publication links and final access check

The supplied code repository is publicly readable and contains both analysis notebooks:
https://github.com/natemaret/singleviper-v2

Processed-data sharing link:
https://drive.google.com/drive/folders/1bcLhHlsWOD4nCdoLHav-RNOZfocZfXsE?usp=sharing

Both public access and processed-data contents have been verified.

The current review adds a descriptive script, verification checks, revised prose,
and derived summary tables locally. These additions have NOT been pushed/uploaded.
The public links already provide the original experimental workflow and inputs.
To make the public deposit match the reviewed paper exactly:

1. Extract SingleViper_benchmark_code.zip and merge the contents of its
   SingleViper-Python folder into a local checkout of your existing public
   singleviper-v2 repository. Preserve the python/ and reports/ paths. Review
   the changes, then commit and push them with your own GitHub credentials.
   This updates analyze_reviewed_outputs.py, verify_report_evidence.py, the
   manuscript, figure builder, documentation, and release checksums together.
2. Upload the newly prepared SingleViper_processed_data.zip to the existing
   shared Drive folder as a new, dated reviewed release. Keep the older deposit
   if useful. Upload the corresponding SHA256SUMS_DATA.json and data dictionary
   from reproducibility/ beside it. The new archive includes review-derived
   tables. Original experimental matrices, predictions, and networks are unchanged.
3. Check both links in a private browser. Download the new archives and verify
   their checksums. The report's URLs do not need changing if these same locations
   continue to host the files. Do not replace them with fabricated deposit URLs.

This is a publication synchronization step, not a request to rerun experiments.
No remote repository, data, or sharing settings were changed by the revision.
