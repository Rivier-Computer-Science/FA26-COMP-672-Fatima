# SMS Spam Detection Using Word and Character-Level TF-IDF Features

**Student:** Bushra Fatima  
**Course:** COMP-672, Fall 2026  
**Application:** English SMS spam classification (CPU-only research prototype)

## Research question

Does adding character-level TF-IDF features to a word-level logistic regression classifier improve SMS spam detection, particularly for messages containing unfamiliar vocabulary? The primary metric is macro F1. A final test gain of at least 0.02 was defined as practically meaningful before final evaluation. The frozen evaluation protocol is in [docs/experiment_plan.md](docs/experiment_plan.md).

## Dataset and fixed splits

The project uses Almeida and Hidalgo's SMS Spam Collection (UCI Machine Learning Repository, CC BY 4.0, DOI: [10.24432/C5CC84](https://doi.org/10.24432/C5CC84)). Of 5,574 original lines, 415 normalized duplicates were removed; no invalid or conflicting-label rows were reported. The retained 5,159 messages form 4,840 identified groups. See [data/README.md](data/README.md), [data/data_summary.json](data/data_summary.json) and [data/split_ids.csv](data/split_ids.csv) for provenance, checksum, exact split rules and identifiers.

| Split | Ham | Spam | Total |
|---|---:|---:|---:|
| Training | 3164 | 382 | 3546 |
| Development | 677 | 82 | 759 |
| Test | 676 | 178 | 854 |

Raw and processed message text is intentionally excluded from version control. The download script reconstructs the local files. Do not publish raw messages, the private failure review or personal identifiers. Group-aware splitting reduces but cannot eliminate related-message leakage. The largest test group contains 127 messages (123 spam, 4 ham); its influence is reported separately.

## Models and course connection

- Baseline: word TF-IDF unigrams and bigrams, followed by logistic regression.
- Proposed: the same word representation plus character TF-IDF 3–5 grams, followed by the same logistic regression settings.
- Both branches use lowercase text, minimum document frequency 2, sublinear term frequency, smoothed IDF and L2 normalization. The baseline tokenizer includes single-character word tokens. The combined branches are separately normalized and concatenated with equal weights, with no further joint normalization.
- Classifier: C=1, lbfgs, max_iter=1000, random seed 42; the default classification rule is unchanged. Features and weights are fitted on training data only. No external pretrained model is used.

Chapter 2 (words and tokens) motivates word tokenization and character sequences; Chapter 4 (logistic regression and text classification) motivates the classifier and evaluation; Chapter 5 (embeddings and vector representations) motivates weighted sparse text vectors. TF-IDF here is a sparse representation, not a learned dense embedding. The actual teaching-week mapping must be verified against the course schedule in the report.

## Setup

The recorded experiment used Windows 11, Python 3.12.16 and CPU computation. See `requirements.txt` for pinned package versions and [docs/runtime_and_hardware.md](docs/runtime_and_hardware.md) for machine information. Use the instructor-assigned repository and run commands from its root folder in Anaconda Prompt (Windows) or the equivalent shell.

```cmd
git clone https://github.com/Rivier-Computer-Science/FA26-COMP-672-Fatima.git
cd FA26-COMP-672-Fatima
conda create -n comp672_spam python=3.12.16 -y
conda activate comp672_spam
python -m pip install -r requirements.txt
python -m pip check
```

Use a different environment name if `comp672_spam` already exists. Exact package availability may depend on the platform and package index. No GPU or paid API is needed. Internet access is required for the first dataset download and package installation.

## Reproduce the workflow

Run in order, ideally in a separate clean clone so that original committed evidence is not overwritten:

```cmd
python src/prepare_data.py
git diff --exit-code -- data/split_ids.csv data/data_summary.json
python src/train_baseline.py
python src/train_proposed.py
python src/evaluate_final.py
python src/analyze_failures.py
python -m pytest -q tests/test_inference.py
python src/predict.py --demo
```

Stop if the data comparison fails; investigate the source checksum, split rules and software versions rather than tuning a new split. The final evaluation script checks the frozen model configurations and split manifest, trains both classifiers on training data only and writes test predictions, metrics and confusion plots. It also regenerates the paired group bootstrap and vocabulary/group diagnostics. `analyze_failures.py` regenerates case selection and outcome counts; the qualitative interpretations in `docs/failure_analysis.md` are separately reviewed prose and are not automatically generated. All 11 inference tests use synthetic training data. Timings and small floating-point differences can vary by environment. Do not commit changed timing outputs merely because a reproduction run was executed.

No binary model weights are required: the commands above reconstruct both fitted classifiers from the fixed training split. For interactive inference run:

```cmd
python src/predict.py
```

Type an SMS at `SMS>` and press Enter. Enter `:quit` to exit. The program retrains from the frozen training split, does not load test messages and does not save arbitrary interactive inputs. Empty or featureless messages produce warnings. The eight fixed demo inputs in `results/inference_demo.csv` are synthetic, not extra test-set evidence.

## Repository structure

| Path | Purpose |
|---|---|
| `src/prepare_data.py` | Download, cleaning, grouped splitting |
| `src/train_baseline.py` | Baseline training and development metrics |
| `src/train_proposed.py` | Combined features and development comparison |
| `src/evaluate_final.py` | Final evaluation, bootstrap and subset diagnostics |
| `src/analyze_failures.py` | Select and summarize test cases |
| `src/predict.py` | Interactive classification and synthetic demo |
| `tests/test_inference.py` | Automated tests |
| `data/` | Public data instructions, manifest and summary; ignored local text files |
| `results/` | Configurations, predictions, comparison tables, bootstrap draws and figures |
| `docs/` | Experimental protocol, failure analysis, hardware and assistance documentation |

## Results

| Metric | Baseline | Proposed |
|---|---:|---:|
| Development macro F1 | 0.826902 | 0.897709 |
| Test accuracy | 0.939110 | 0.964871 |
| Test macro F1 | 0.895955 | 0.943134 |
| Test spam precision | 1.000000 | 1.000000 |
| Test spam recall | 0.707865 | 0.831461 |
| Test spam F1 | 0.828947 | 0.907975 |

Macro F1 is the unweighted mean of the F1 scores for ham and spam. The observed test gain of 0.047179 exceeds the predefined 0.02 threshold. The 95% paired percentile bootstrap interval is [0.035070, 0.115404], from 5,000 valid draws resampling the same 705 identified test groups for both models. It reflects held-out group sampling variability, not training variability or guaranteed deployment performance.

The gain is about 0.0807 on the high-unfamiliar-vocabulary subset (139 messages) and 0.0372 on the lower-unfamiliar subset (714 messages). One no-word-token message is reported separately. Subset gains have not been statistically compared and class compositions differ. Removing the largest identified group yields a gain of about 0.0810. The proposed model recovered 22 baseline errors and missed 30 spam messages; neither model produced a false positive on this particular test set. See [results/test_comparison.csv](results/test_comparison.csv), [results/bootstrap_summary.json](results/bootstrap_summary.json), [results/test_diagnostics.csv](results/test_diagnostics.csv), and [docs/failure_analysis.md](docs/failure_analysis.md).

The word-only model has 9,407 features; the combined model has 64,661. In the original final run, training took approximately 0.473 and 2.109 seconds, respectively, and batch prediction of 854 messages took 0.063 and 0.393 seconds. These are single-run measurements, not benchmarks; prediction timing excludes the separate probability calculation. The two-branch concatenation changes feature magnitude and effective regularization as well as representation size. Therefore the result does not isolate individual character sequences.

## Responsible use and limitations

This is an experimental English-language classifier, not a production spam filter. Older SMS data, class imbalance, related templates, missing sender/conversation context and uncertain labels limit generalization. Both models misclassified the synthetic modified-spelling message; extra recognized features did not ensure correctness. The models can also assign a label to numeric fragments. Do not silently delete messages or treat probabilities as calibrated certainty. A real deployment would require contemporary consented or licensed data, evaluation across dialects and languages, privacy protections, and human review of uncertain decisions.

## Sources and assistance

- Jurafsky, D. and Martin, J. H., *Speech and Language Processing*, 3rd edition draft, August 2026, [official textbook](https://web.stanford.edu/~jurafsky/slp3/).
- Almeida, T. and Hidalgo, J. (2011), *SMS Spam Collection*, UCI, [dataset DOI](https://doi.org/10.24432/C5CC84).
- [scikit-learn](https://scikit-learn.org/), [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/), [pytest](https://docs.pytest.org/) — versions are recorded in `requirements.txt`.
- Generative AI (ChatGPT) provided research planning, drafted the Python implementation and tests, assisted with debugging, interpreted saved results, drafted documentation and independently checked exported prediction-based metrics and bootstrap calculations. Student and any human assistance must be attributed accurately; see `docs/acknowledgments.md` for the account of actual contributions and review. Do not claim independent authorship of AI-generated material.

Repository license: see [LICENSE](LICENSE). The dataset is separately licensed as noted above.
