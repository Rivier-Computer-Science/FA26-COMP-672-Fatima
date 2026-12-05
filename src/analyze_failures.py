"""Select actual held-out cases for qualitative review; do not fit or tune models.
Run: python src/analyze_failures.py
Only the ignored local review file contains original SMS text.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
LOCAL = ROOT / 'data' / 'processed'


def select_cases(paired):
    df = paired.copy()
    base = df.baseline_prediction.eq(df.true_label)
    prop = df.proposed_prediction.eq(df.true_label)
    df['outcome'] = 'both_wrong'
    df.loc[base & prop, 'outcome'] = 'both_correct'
    df.loc[~base & prop, 'outcome'] = 'recovered'
    df.loc[base & ~prop, 'outcome'] = 'regression'
    summary = (df.groupby(['outcome', 'true_label']).size().rename('n_examples')
               .reset_index())
    # Purposive diagnostic sample, not a random estimate of error prevalence.
    # Prefer distinct groups and unfamiliar-vocabulary cases within error categories.
    df['high_unfamiliar'] = df.vocabulary_subset.eq('high_unfamiliar')
    df = df.sort_values(['high_unfamiliar', 'example_id'], ascending=[False, True])
    chosen, used_ids, used_groups = [], set(), set()
    def take(outcome, label=None, limit=1):
        candidates = df.loc[df.outcome.eq(outcome)]
        if label is not None:
            candidates = candidates.loc[candidates.true_label.eq(label)]
        n = 0
        for row in candidates.itertuples(index=False):
            if row.example_id in used_ids or row.group_id in used_groups:
                continue
            chosen.append(row.example_id)
            used_ids.add(row.example_id)
            used_groups.add(row.group_id)
            n += 1
            if n == limit:
                break
    take('both_wrong', limit=3)
    take('recovered', limit=3)
    take('regression', limit=2)
    take('both_correct', 'ham')
    take('both_correct', 'spam')
    # If diversity constraints yield too few cases, retain additional distinct examples.
    if len(chosen) < 5:
        for row in df.itertuples(index=False):
            if row.example_id not in used_ids:
                chosen.append(row.example_id)
                used_ids.add(row.example_id)
            if len(chosen) >= 5:
                break
    columns = ['example_id','group_id','outcome','true_label','baseline_prediction',
               'proposed_prediction','baseline_spam_probability','proposed_spam_probability',
               'word_token_count','unknown_token_count','unknown_fraction','vocabulary_subset']
    selected = df.set_index('example_id').loc[chosen].reset_index()[columns]
    return summary, selected


def main():
    paired = pd.read_csv(RESULTS / 'paired_test_predictions.csv', dtype={'example_id':str,'group_id':str})
    raw = pd.read_csv(LOCAL / 'test.csv', dtype=str, keep_default_na=False)
    if not paired.example_id.is_unique or not raw.example_id.is_unique:
        raise ValueError('Duplicate example identifiers')
    if set(paired.example_id) != set(raw.example_id):
        raise ValueError('Prediction and test identifiers differ')
    for column in ('true_label','baseline_prediction','proposed_prediction'):
        if not paired[column].isin(['ham','spam']).all():
            raise ValueError(f'Unexpected label: {column}')
    check = paired.merge(raw[['example_id','group_id','label']], on='example_id', validate='one_to_one', suffixes=('', '_raw'))
    if not (check.true_label.eq(check.label) & check.group_id.eq(check.group_id_raw)).all():
        raise ValueError('Prediction labels or group identifiers do not match the test data')
    summary, selected = select_cases(paired)
    summary.to_csv(RESULTS / 'failure_outcomes.csv', index=False)
    selected.to_csv(RESULTS / 'failure_review_candidates.csv', index=False)
    local = selected.merge(raw[['example_id','text']], on='example_id', validate='one_to_one')
    lines = ['PRIVATE LOCAL REVIEW - DO NOT UPLOAD OR SHARE RAW SMS TEXT',
             'Cases are selected for diagnostic diversity, not statistical representativeness.',
             'For each case, write a paraphrase without names, phone numbers, addresses, links or other identifiers.',
             'Explain plausible language cues and limitations; do not assert an untested causal explanation.', '']
    for row in local.itertuples(index=False):
        lines.extend([f'{row.example_id} | {row.outcome} | {row.vocabulary_subset}',
                      f'True: {row.true_label} | Baseline: {row.baseline_prediction} | Proposed: {row.proposed_prediction}',
                      f'Spam probabilities: baseline={row.baseline_spam_probability:.4f}, proposed={row.proposed_spam_probability:.4f}',
                      f'Unfamiliar tokens: {row.unknown_token_count}/{row.word_token_count}',
                      f'Original SMS (local only): {row.text}',
                      'Privacy-safe paraphrase:', 'Possible explanation:', ''])
    (LOCAL / 'failure_review_local.txt').write_text('\n'.join(lines), encoding='utf-8')
    print('Prediction outcome counts:')
    print(summary.to_string(index=False))
    print('\nSelected diagnostic cases (no raw text):')
    print(selected[['example_id','outcome','true_label','baseline_prediction','proposed_prediction','vocabulary_subset']].to_string(index=False))
    print(f'\nSelected {len(selected)} cases; {selected.group_id.nunique()} distinct groups.')
    print('Saved results/failure_outcomes.csv and results/failure_review_candidates.csv.')
    print('Private review: data/processed/failure_review_local.txt (do not commit).')


if __name__ == '__main__':
    main()
