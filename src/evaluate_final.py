"""Run the frozen final comparison; execute from repository root.
No model selection or tuning is performed. Raw SMS text is never exported.
"""
import json
import time
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from train_baseline import (ROOT, RESULTS, LABELS, SEED, WORD_SETTINGS,
                            CLASSIFIER_SETTINGS, read_split, make_baseline, evaluate)
from train_proposed import CHAR_SETTINGS, make_proposed

BOOTSTRAPS = 5000
OOV_THRESHOLD = 0.25
MIN_GAIN = 0.02
LARGEST_GROUP = 'sms_00012'


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def check_protocol(train, dev, test):
    baseline = load_json(RESULTS / 'baseline_config.json')
    proposed = load_json(RESULTS / 'proposed_config.json')
    for config in (baseline, proposed):
        expected = dict(seed=SEED, word_tfidf=WORD_SETTINGS,
                        logistic_regression=CLASSIFIER_SETTINGS,
                        primary_metric='macro_f1', minimum_meaningful_gain=MIN_GAIN,
                        training_rows=len(train), development_rows=len(dev), test_data_used=False)
        for key, value in expected.items():
            if config.get(key) != json.loads(json.dumps(value)):
                raise ValueError(f'Frozen configuration mismatch: {key}')
    if proposed['char_tfidf'] != json.loads(json.dumps(CHAR_SETTINGS)) or proposed['feature_weights'] != {'word': 1, 'char': 1}:
        raise ValueError('Frozen character settings mismatch')
    for a, b in combinations((train, dev, test), 2):
        for column in ('example_id', 'group_id'):
            if set(a[column]) & set(b[column]):
                raise ValueError(f'Cross-split overlap: {column}')
    cols = ['example_id', 'group_id', 'split']
    manifest = pd.read_csv(ROOT / 'data' / 'split_ids.csv', dtype=str, keep_default_na=False)
    actual = pd.concat([train[cols], dev[cols], test[cols]], ignore_index=True)
    if not manifest[cols].sort_values('example_id').reset_index(drop=True).equals(actual.sort_values('example_id').reset_index(drop=True)):
        raise ValueError('Data does not match frozen split manifest')
    return baseline, proposed


def macro_from_counts(counts):
    # Row-major confusion counts: ham/ham, ham/spam, spam/ham, spam/spam.
    tn, fp, fn, tp = np.moveaxis(np.asarray(counts), -1, 0)
    ham_den, spam_den = 2 * tn + fp + fn, 2 * tp + fp + fn
    ham = np.divide(2 * tn, ham_den, out=np.zeros_like(tn, dtype=float), where=ham_den != 0)
    spam = np.divide(2 * tp, spam_den, out=np.zeros_like(tp, dtype=float), where=spam_den != 0)
    return (ham + spam) / 2


def group_bootstrap(df, iterations=BOOTSTRAPS):
    groups = []
    for _, group in df.groupby('group_id', sort=True):
        counts = [confusion_matrix(group.true_label, group[col], labels=LABELS).ravel()
                  for col in ('baseline_prediction', 'proposed_prediction')]
        groups.append(counts)
    counts = np.asarray(groups, dtype=np.int64)
    rng = np.random.default_rng(SEED)
    rows = []
    for i in range(iterations):
        sampled = rng.integers(0, len(counts), size=len(counts))
        cm = counts[sampled].sum(axis=0)
        tn, fp, fn, tp = cm[0]
        if tn + fp == 0 or fn + tp == 0:
            rows.append((i + 1, False, None, None, None))
            continue
        baseline, proposed = macro_from_counts(cm)
        rows.append((i + 1, True, baseline, proposed, proposed - baseline))
    draws = pd.DataFrame(rows, columns=['iteration', 'valid', 'baseline_macro_f1', 'proposed_macro_f1', 'difference'])
    valid = draws.loc[draws.valid, 'difference']
    if valid.empty:
        raise ValueError('No valid bootstrap draws')
    low, high = np.percentile(valid, [2.5, 97.5])
    point = macro_from_counts(counts.sum(axis=0))
    summary = dict(seed=SEED, iterations=iterations, valid_iterations=len(valid),
                   excluded_iterations=iterations-len(valid), resampling_unit='message group',
                   test_groups=len(counts), confidence_level=0.95, method='paired percentile bootstrap',
                   observed_difference=float(point[1]-point[0]), ci_lower=float(low), ci_upper=float(high))
    return draws, summary


def vocabulary_familiarity(vectorizer, texts):
    # Use the same preprocessing and tokenizer as the fitted word TF-IDF.
    preprocess = vectorizer.build_preprocessor()
    tokenize = vectorizer.build_tokenizer()
    vocab = vectorizer.vocabulary_
    rows = []
    for text in texts:
        tokens = tokenize(preprocess(text))
        unknown = sum(token not in vocab for token in tokens)
        fraction = unknown / len(tokens) if tokens else None
        subset = ('no_word_tokens' if fraction is None else
                  'high_unfamiliar' if fraction >= OOV_THRESHOLD else 'lower_unfamiliar')
        rows.append((len(tokens), unknown, fraction, subset))
    return pd.DataFrame(rows, columns=['word_token_count', 'unknown_token_count', 'unknown_fraction', 'vocabulary_subset'])


def subset_summary(df, name):
    row = dict(subset=name, n_examples=len(df), n_groups=df.group_id.nunique(),
               ham=int(df.true_label.eq('ham').sum()), spam=int(df.true_label.eq('spam').sum()))
    for model in ('baseline', 'proposed'):
        pred = df[f'{model}_prediction']
        # Macro F1 is deliberately not reported for single-class or empty subsets.
        row[f'{model}_accuracy'] = float(pred.eq(df.true_label).mean()) if len(df) else None
        row[f'{model}_macro_f1'] = float(f1_score(df.true_label, pred, labels=LABELS, average='macro', zero_division=0)) if row['ham'] and row['spam'] else None
        row[f'{model}_spam_recall'] = float(pred[df.true_label.eq('spam')].eq('spam').mean()) if row['spam'] else None
    for metric in ('macro_f1', 'accuracy', 'spam_recall'):
        a, b = row[f'baseline_{metric}'], row[f'proposed_{metric}']
        row[f'{metric}_difference'] = b-a if a is not None and b is not None else None
    return row


def main():
    train, dev, test = (read_split(name) for name in ('train', 'dev', 'test'))
    base_config, prop_config = check_protocol(train, dev, test)
    models = {'baseline': make_baseline(), 'proposed': make_proposed()}
    metrics = {}
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(train.text, train.label)
        fit_seconds = time.perf_counter() - start
        features = model.named_steps['features']
        if name == 'baseline':
            if len(features.vocabulary_) != base_config['word_feature_count']:
                raise ValueError('Baseline vocabulary size differs from frozen configuration')
        else:
            branches = dict(features.transformer_list)
            if (len(branches['word'].vocabulary_) != prop_config['word_feature_count'] or
                    len(branches['char'].vocabulary_) != prop_config['char_feature_count']):
                raise ValueError('Proposed vocabulary size differs from frozen configuration')
        metrics[name] = evaluate(model, test, name, 'test', fit_seconds)
    keys = ('accuracy', 'macro_f1', 'spam_precision', 'spam_recall', 'spam_f1', 'ham_f1', 'fit_seconds', 'predict_seconds')
    comparison = pd.DataFrame([dict(metric=k, baseline=metrics['baseline'][k], proposed=metrics['proposed'][k],
                                    difference=metrics['proposed'][k]-metrics['baseline'][k]) for k in keys])
    comparison.to_csv(RESULTS / 'test_comparison.csv', index=False)
    paired = test[['example_id', 'group_id', 'label']].rename(columns={'label':'true_label'}).reset_index(drop=True)
    for name in models:
        pred = pd.read_csv(RESULTS / f'{name}_test_predictions.csv', dtype={'example_id':str, 'group_id':str})
        cols = ['example_id', 'group_id', 'true_label']
        if not paired[cols].equals(pred[cols]):
            raise ValueError('Predictions do not align with frozen test examples')
        paired[f'{name}_prediction'] = pred.predicted_label
        paired[f'{name}_spam_probability'] = pred.spam_probability
    draws, interval = group_bootstrap(paired)
    draws.to_csv(RESULTS / 'bootstrap_draws.csv', index=False)
    interval['minimum_meaningful_gain'] = MIN_GAIN
    interval['point_estimate_meets_criterion'] = interval['observed_difference'] >= MIN_GAIN
    save_json(RESULTS / 'bootstrap_summary.json', interval)
    vocab = vocabulary_familiarity(models['baseline'].named_steps['features'], test.text)
    paired = pd.concat([paired, vocab], axis=1)
    paired.to_csv(RESULTS / 'paired_test_predictions.csv', index=False)
    subsets = [subset_summary(paired, 'all_test')]
    for subset in ('high_unfamiliar', 'lower_unfamiliar', 'no_word_tokens'):
        subsets.append(subset_summary(paired.loc[paired.vocabulary_subset.eq(subset)], subset))
    subsets.append(subset_summary(paired.loc[paired.group_id.ne(LARGEST_GROUP)], 'without_sms_00012'))
    subsets.append(subset_summary(paired.loc[paired.group_id.eq(LARGEST_GROUP)], 'sms_00012_only'))
    diagnostic = pd.DataFrame(subsets)
    diagnostic.to_csv(RESULTS / 'test_diagnostics.csv', index=False)
    print('Frozen final evaluation complete. No model tuning performed.')
    print(f'Train: {len(train)} | Dev: {len(dev)} | Test: {len(test)} | Test groups: {test.group_id.nunique()}')
    print(comparison.to_string(index=False, float_format=lambda v: f'{v:.6f}'))
    print('Baseline confusion:', metrics['baseline']['confusion_matrix'])
    print('Proposed confusion:', metrics['proposed']['confusion_matrix'])
    print('Bootstrap:', json.dumps(interval, indent=2))
    print('Diagnostic subsets:')
    print(diagnostic[['subset','n_examples','ham','spam','baseline_macro_f1','proposed_macro_f1']].to_string(index=False))
    print('Saved metrics, predictions, confidence interval, diagnostic tables and confusion figures in results/.')


if __name__ == '__main__':
    main()
