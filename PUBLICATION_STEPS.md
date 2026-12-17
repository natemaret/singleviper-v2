# Author actions required for public code and data links

No files have been uploaded. The paper currently states this truthfully. The
course requires two public links, so publication remains the submission blocker.

1. Extract `SingleViper_benchmark_code.zip`. On GitHub, sign in to your account and
   create a new **public** repository (for example, named `SingleViper-Python`).
   Upload the CONTENTS of the extracted `SingleViper-Python` folder, preserving
   its directory structure. Include README, dependency files, Python source and
   both standalone notebooks. Review the files before committing. For the full
   tree, Git or GitHub Desktop is easier than a browser upload. Copy the actual
   public repository URL from the browser. Do not use the earlier R repository
   link unless you actually add this Python release there.
2. In Google Drive, create a separate project processed-data folder. Upload
   `SingleViper_processed_data.zip`, this data dictionary, and the checksum file.
   Grant the intended course audience reader access. If permitted, use “Anyone
   with the link — Viewer” so the instructor does not need to request access.
   Copy the actual folder-sharing URL. Do not include unrelated lab data.
3. Open BOTH links in a signed-out/private browser. Confirm that the repository
   lists the Python notebooks and that the processed-data archive downloads.
   The processed inputs are also embedded in the notebooks for direct execution.
4. In `reports/final_report/manuscript_source.json`, replace only the body of the
   `Code and data availability` section with a sentence containing the two real
   links. Supported markup is `<link href="REAL_URL">descriptive text</link>`.
   Keep the original R-workflow acknowledgment in reference [5]. Update the
   pending-publication paragraph at the end of Appendix C to match the release.
   Store the actual links in `reproducibility/publication_links.json` as well.
5. Rebuild with `python python/reports/build_final_report.py`. Check all five
   main-text pages again because link labels can change line wrapping. Submit
   the rebuilt PDF. You can instead edit the Word source and export, but then
   verify its pagination and figure quality separately.

The current PDF is scientifically revised and locally reproducible. It cannot
satisfy the course's public-link requirement until you complete these uploads.
There are no invented repository, notebook, Drive, or DOI deposit links.
