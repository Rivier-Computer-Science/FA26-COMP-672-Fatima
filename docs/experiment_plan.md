\# Final Evaluation Protocol



Student: Bushra Fatima

Course: COMP-672

Semester: Fall 2026



\## Research Question



Does adding character-level TF-IDF features to a word-level logistic regression classifier improve SMS spam detection, particularly for messages containing unfamiliar vocabulary?



\## Frozen Experimental Settings



The model settings recorded in baseline\_config.json and proposed\_config.json will remain unchanged during final evaluation.



Both classifiers will be trained using the same 3,546 training messages.



The development set contains 759 messages. The final held-out test set contains 854 messages.



The original grouped data splits and random seed of 42 will be retained.



\## Development Results



Baseline macro F1: 0.8269

Proposed macro F1: 0.8977

Observed improvement: 0.0708



The proposed representation showed encouraging development performance. Both model configurations are retained for the final comparison.



\## Primary Metric and Success Criterion



Macro F1 is the primary evaluation metric.



A gain of at least 0.02 in final test macro F1 is considered practically meaningful.



Accuracy, precision, recall, class-level F1 scores and confusion matrices will also be reported.



\## Statistical Uncertainty



A paired group-level bootstrap with 5,000 resampling iterations and random seed 42 will estimate a 95% percentile confidence interval for the difference in macro F1.



Message groups will be sampled with replacement. Both models will be evaluated on the same sampled groups in each iteration.



Any bootstrap samples without both classes will be excluded and counted.



\## Diagnostic Analysis



Vocabulary familiarity will be measured using word tokens and the fitted baseline unigram vocabulary.



Messages with at least 25% unrecognized tokens will form the high unfamiliar-vocabulary subset. The remaining token-containing messages will form the comparison subset.



Subset sizes, class distributions and classification performance will be reported.



The influence of the largest identified test spam group, sms\_00012, will also be examined by calculating comparative metrics with and without that group.



These diagnostics will not be used to tune either model.



\## Failure Analysis



At least five representative examples spanning successful and unsuccessful predictions will be inspected.



Analysis will consider vocabulary limitations, spelling variation, misleading language and other plausible causes.



Personal information in message examples will be redacted where necessary.



\## Computational Tradeoffs



Feature dimensionality, training time and prediction time will be compared.



The additional computational cost of character-level features will be discussed.



\## Evaluation Restrictions



Final test results will not be used to change model settings, select thresholds or regenerate data splits.



Positive and negative findings will be reported honestly.



Generative AI assistance and the student's own contribution will be acknowledged accurately.

