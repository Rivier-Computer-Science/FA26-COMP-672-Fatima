# Dataset and split protocol

Source: Almeida, T. and Hidalgo, J. (2011). SMS Spam Collection [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84

Dataset page: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

Run `python src/prepare_data.py` from the repository root in the project environment. The script downloads the official ZIP if needed. It reads the label and message separated by the first tab and assigns IDs based on original file line numbers. It excludes invalid rows, removes all rows with conflicting labels for the same normalized message, and keeps the first example of each remaining normalized duplicate. Normalization for duplicate detection uses Unicode NFKC, case folding, and whitespace collapse. Original retained text is preserved for modeling.

For group assignment only, the script normalizes number sequences, URLs, email addresses, punctuation and whitespace. It groups identical templates and links pairs with cosine similarity of at least 0.85 using stateless hashed character 3–5 grams (2^20 features). Connected components define the groups. This grouping uses no trained vocabulary or model; it establishes split boundaries, not predictive features. With seed 42, 20 approximately stratified group folds are generated; folds 0–13 are training, 14–16 development and 17–19 test. No identified group crosses a split. The dataset has no reliable sender or conversation identifiers, so undetected related messages remain a limitation. Actual split sizes may differ from 70/15/15.

`split_ids.csv` records the fixed example IDs, group IDs and split assignments. `data_summary.json` records counts, settings and the raw file SHA-256 checksum. The raw messages and processed text files remain local because SMS messages may contain personal details. Do not publish raw messages or identifying information. The final test set is reserved for final evaluation after model settings are fixed. All predictive feature fitting must use training data only.

## Observed Split Distribution and Limitations

The prepared dataset contains 5,159 messages across 4,840 message groups.

- Training: 3,546 messages and 3,406 groups.
- Development: 759 messages and 729 groups.
- Testing: 854 messages and 705 groups.

The test set contains 178 spam messages, including 123 from the largest identified spam group, sms_00012. This explains much of the higher spam proportion in the test set.

The original group-aware splits are retained to preserve reproducibility and reduce leakage. Both classifiers will use identical splits.

Uncertainty will be estimated using paired group-level bootstrap resampling. An additional diagnostic will examine the influence of the largest spam group without using the test results for model selection.

The grouping method reduces leakage risk but cannot guarantee that every related message has been identified.
