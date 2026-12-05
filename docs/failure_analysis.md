# Example-Level Failure Analysis

**Project:** SMS Spam Detection Using Word and Character-Level TF-IDF Features  
**Student:** Bushra Fatima  
**Course:** COMP-672, Fall 2026

## Prediction outcomes

The fixed held-out test set contains 854 messages. Both classifiers correctly classified 676 legitimate messages and 126 spam messages. The combined word-and-character model recovered 22 spam messages missed by the word-only baseline. Both models missed another 30 spam messages, and no baseline-correct predictions became incorrect in this test set. Missed spam decreased from 52 to 30 (a 42.31% relative reduction). Neither model produced a false positive on this particular test set.

## Review method

Eight examples from eight distinct identified message groups were selected by `src/analyze_failures.py` for diagnostic diversity: three shared failures, three recovered spam messages and two shared successes. The examples are not a random or statistically representative sample. The original messages were inspected to identify observable language characteristics; only privacy-safe paraphrases are included below. The probabilities are model estimates, not calibrated guarantees. Explanations are plausible interpretations, not causal feature attributions. No model settings were changed in response to the final test results.

| Example ID | True label | Baseline prediction | Proposed prediction | Baseline spam probability | Proposed spam probability | Unfamiliar word tokens |
|---|---|---|---|---:|---:|---:|
| sms_00532 | Spam | Ham | Ham | 0.2664 | 0.4576 | 10/24 |
| sms_02771 | Spam | Ham | Ham | 0.2285 | 0.2039 | 8/29 |
| sms_03303 | Spam | Ham | Ham | 0.2258 | 0.1568 | 5/8 |
| sms_00908 | Spam | Ham | Spam | 0.4582 | 0.5604 | 10/26 |
| sms_03549 | Spam | Ham | Spam | 0.3786 | 0.5012 | 11/30 |
| sms_00115 | Spam | Ham | Spam | 0.4358 | 0.5893 | 3/27 |
| sms_00133 | Ham | Ham | Ham | 0.1719 | 0.1090 | 2/6 |
| sms_00096 | Spam | Spam | Spam | 0.6245 | 0.7105 | 10/29 |

## Shared failures

### sms_00532 — Account reward notification

**Privacy-safe paraphrase:** A message claims that the recipient has unused account reward points and asks them to call and use an identification code before the offer expires.

**Interpretation:** Account-statement language resembles a legitimate service notification, while abbreviations, numeric strings and unfamiliar tokens may weaken the word-only representation. The combined model raises the spam probability from 0.2664 to 0.4576, but it remains below the 0.5 decision boundary. The result is consistent with partial recognition of suspicious patterns, not proof that specific character features caused the increase.

### sms_02771 — Promotional sports competition

**Privacy-safe paraphrase:** A restaurant promotion invites the recipient to purchase qualifying meals and drinks for a chance to win a sports-related experience.

**Interpretation:** The message mixes ordinary conversational phrasing, product names and a competition offer. It lacks some conspicuous cues seen in direct prize-claim spam. Both classifiers predict ham, and the combined model lowers the spam probability from 0.2285 to 0.2039. Character features do not resolve every type of commercial promotion, particularly when its vocabulary resembles ordinary messages.

### sms_03303 — Short acknowledgment

**Privacy-safe paraphrase:** A short, abbreviated message thanks the recipient for sending a text and ends with a greeting.

**Interpretation:** The message resembles a personal acknowledgment rather than a typical advertisement. Five of its eight word tokens are unfamiliar, and its short length provides limited context. Both models predict ham, with the combined model assigning a lower spam probability. The dataset labels it spam, but the visible text alone does not establish why it was labeled that way. Missing conversation context or ambiguous labeling is a plausible limitation.

## Recovered spam messages

### sms_00908 — Entertainment promotion

**Privacy-safe paraphrase:** A promotional message advertises entertainment updates and a game competition, inviting the recipient to use a mobile service or reply to a short code.

**Interpretation:** The text contains unfamiliar entertainment names, a spelling error, a prize cue and mobile-service instructions. Character sequences may retain useful fragments even when whole words are unfamiliar. The spam probability increases from 0.4582 to 0.5604, changing the prediction from ham to spam. The exact features responsible for the change were not isolated.

### sms_03549 — Paid mobile content promotion

**Privacy-safe paraphrase:** A message advertises adult mobile content through a paid service and gives abbreviated reply and cancellation instructions.

**Interpretation:** Abbreviated words, punctuation, pricing and subscription instructions offer patterns that character-level features may help represent. Eleven of 30 word tokens are unfamiliar. The spam probability rises from 0.3786 to 0.5012, just above the 0.5 boundary. This is a recovered prediction, but it is especially borderline and should not be described as a confident detection.

### sms_00115 — Urgent prize claim

**Privacy-safe paraphrase:** A message claims that the recipient has won a large cash prize and must call with a claim code before a short deadline.

**Interpretation:** The message combines prize language, urgency, an unusual opening fragment, abbreviated time and billing terms. Although only three of 27 word tokens are unfamiliar, the character representation may capture additional patterns beyond whole-word features. The spam probability increases from 0.4358 to 0.5893. This case shows that recovered predictions are not limited to the high-unfamiliar-vocabulary subset.

## Shared successes

### sms_00133 — Personal scheduling message

**Privacy-safe paraphrase:** A person says they will call tomorrow and asks the recipient to accommodate the arrangement.

**Interpretation:** Despite spelling variations and abbreviations, the message has a personal scheduling purpose and no obvious commercial request. Both classifiers correctly predict ham. The combined model reduces the spam probability from 0.1719 to 0.1090. Unfamiliar vocabulary alone is therefore not sufficient evidence of spam.

### sms_00096 — Ringtone advertisement

**Privacy-safe paraphrase:** A message offers a free ringtone, instructs the recipient to reply with a keyword to a mobile short code, and includes service and pricing information.

**Interpretation:** Familiar promotional phrases and reply instructions provide useful word-level cues even though ten of 29 tokens are unfamiliar. Both models correctly predict spam, and the combined model raises the spam probability from 0.6245 to 0.7105. This is consistent with the character branch supplementing already useful word features.

## Main findings and limitations

The reviewed examples suggest three recurring issues: unfamiliar vocabulary and abbreviations; legitimate-looking or indirect promotional wording; and short messages with insufficient context. Character features helped recover some promotional spam but did not solve every case and sometimes reduced the estimated spam probability of actual spam. The combined representation also changes feature dimensionality and vector magnitude because the two branches are normalized separately; the experiment does not isolate individual character sequences or prove that spelling variation alone caused the gains.

The quantitative vocabulary diagnostic provides complementary evidence: macro F1 increased by approximately 8.07 percentage points on the high-unfamiliar subset and 3.72 points on the lower-unfamiliar subset. These subsets have different class compositions and sizes, and the difference between their gains has not been separately tested for statistical significance. Excluding the largest identified message group still produced a positive gain of approximately 8.10 percentage points. These are fixed-test diagnostics, not opportunities to tune the models.

The eight reviewed examples explain possible mechanisms but cannot establish the frequency of each failure type across all 30 remaining errors. The dataset lacks reliable conversation and sender context. The absence of false positives or regressions on this test set does not guarantee the same behavior in deployment. A practical spam-filtering system should allow users to review uncertain predictions rather than silently delete messages.

## Assistance and review

Generative AI assisted in organizing the supplied experimental evidence, paraphrasing the reviewed messages and drafting these interpretations. The student should review the interpretations against the original local examples, confirm their accuracy, and document their actual contribution. Original SMS text is not included in this document.
