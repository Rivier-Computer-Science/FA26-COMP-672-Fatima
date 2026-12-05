"""Interactive SMS classification using the frozen experiment models.
Run: python src/predict.py [--demo]
No test messages are loaded; arbitrary interactive inputs are not saved.
"""
import argparse
import json

import pandas as pd

from train_baseline import (ROOT, RESULTS, WORD_SETTINGS, CLASSIFIER_SETTINGS,
                            SEED, make_baseline, read_split)
from train_proposed import CHAR_SETTINGS, make_proposed


def fit_models(train):
    models = {'baseline': make_baseline(), 'proposed': make_proposed()}
    for model in models.values():
        model.fit(train['text'], train['label'])
    return models


def load_models():
    train = read_split('train')
    cols = ['example_id', 'group_id', 'split']
    manifest = pd.read_csv(ROOT / 'data' / 'split_ids.csv', dtype=str, keep_default_na=False)
    expected = manifest.loc[manifest['split'].eq('train'), cols]
    def ordered(df):
        return df[cols].sort_values('example_id').reset_index(drop=True)
    if not ordered(train).equals(ordered(expected)):
        raise ValueError('Training rows do not match the frozen split manifest')
    configs = {name: json.loads((RESULTS / f'{name}_config.json').read_text(encoding='utf-8'))
               for name in ('baseline', 'proposed')}
    for cfg in configs.values():
        for key, value in dict(seed=SEED, word_tfidf=WORD_SETTINGS,
                               logistic_regression=CLASSIFIER_SETTINGS,
                               training_rows=len(train), test_data_used=False).items():
            if cfg.get(key) != json.loads(json.dumps(value)):
                raise ValueError(f'Frozen configuration mismatch: {key}')
    if configs['proposed']['char_tfidf'] != json.loads(json.dumps(CHAR_SETTINGS)) or configs['proposed']['feature_weights'] != {'word': 1, 'char': 1}:
        raise ValueError('Frozen character settings mismatch')
    models = fit_models(train)
    word = models['baseline'].named_steps['features']
    branches = dict(models['proposed'].named_steps['features'].transformer_list)
    if (len(word.vocabulary_) != configs['baseline']['word_feature_count'] or
        len(branches['word'].vocabulary_) != configs['proposed']['word_feature_count'] or
        len(branches['char'].vocabulary_) != configs['proposed']['char_feature_count']):
        raise ValueError('Fitted feature counts differ from frozen settings')
    print(f'Both models fitted on {len(train)} training messages. No test text loaded.')
    return models


def classify_message(message, models):
    """Return one result per model. Abstain on invalid or featureless inputs."""
    if not isinstance(message, str):
        warning = 'Input must be text.'
    elif not message.strip():
        warning = 'Empty message: enter some text.'
    elif not any(c.isalnum() for c in message):
        warning = 'No letters or digits: enter a meaningful message.'
    else:
        warning = None
    rows = []
    for name, model in models.items():
        row = dict(model=name, status='abstained', prediction=None,
                   spam_probability=None, recognized_features=0, warning=warning)
        if warning is None:
            vector = model.named_steps['features'].transform([message])
            row['recognized_features'] = int(vector.nnz)
            if not vector.nnz:
                row['warning'] = 'No recognized features for this model.'
            else:
                classifier = model.named_steps['classifier']
                idx = list(classifier.classes_).index('spam')
                row.update(status='classified', prediction=str(classifier.predict(vector)[0]),
                           spam_probability=float(classifier.predict_proba(vector)[0, idx]), warning=None)
        rows.append(row)
    return rows


def show(rows):
    for row in rows:
        if row['status'] == 'classified':
            print(f"  {row['model']}: {row['prediction'].upper()} | spam probability: {row['spam_probability']:.4f} | recognized features: {row['recognized_features']}")
        else:
            print(f"  {row['model']}: no prediction - {row['warning']}")


DEMO_CASES = [
    ('normal_ham', 'Hi, I will meet you after class tomorrow.'),
    ('promotional_spam', 'Congratulations! Claim your free cash reward now!'),
    ('modified_spelling', 'Cl4im your fr33 pr1ze today!'),
    ('empty', ''), ('spaces_only', '   '), ('punctuation_only', '!!!'),
    ('unfamiliar_text', 'qzxwvjkl'), ('numbers_and_symbols', '12345 @ # $'),
]


def demo(models):
    records = []
    for case, message in DEMO_CASES:
        print(f'\n{case}: {message!r}')
        rows = classify_message(message, models)
        show(rows)
        records.extend(dict(case=case, input_text=message, **row) for row in rows)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / 'inference_demo.csv'
    pd.DataFrame(records).to_csv(path, index=False)
    print('\nSaved synthetic demonstration results: results/inference_demo.csv')


def interactive(models):
    print('SMS spam detection - experimental demo, not a production filter.')
    print('Enter an SMS or type :quit to exit. Inputs are not saved.')
    while True:
        try:
            message = input('\nSMS> ')
        except (EOFError, KeyboardInterrupt):
            print('\nSession ended.')
            break
        if message.strip().lower() == ':quit':
            print('Session ended.')
            break
        show(classify_message(message, models))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', action='store_true', help='Run and save fixed synthetic demo cases')
    args = parser.parse_args()
    models = load_models()
    if args.demo:
        demo(models)
    else:
        interactive(models)


if __name__ == '__main__':
    main()
