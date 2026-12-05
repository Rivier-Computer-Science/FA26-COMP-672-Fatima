"""Small synthetic-data tests; no final test set is used."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from predict import classify_message, fit_models, interactive


@pytest.fixture(scope='module')
def models():
    # Repeated vocabulary ensures the frozen min_df=2 condition is met.
    train = pd.DataFrame({'text': ['meet after class', 'meet after work',
                                  'meet after lunch', 'free prize claim',
                                  'free prize now', 'free prize today'],
                          'label': ['ham'] * 3 + ['spam'] * 3})
    return fit_models(train)


@pytest.mark.parametrize('message', ['', '   ', '!!!', None, 123])
def test_invalid_inputs_abstain(models, message):
    for row in classify_message(message, models):
        assert row['status'] == 'abstained'
        assert row['prediction'] is None and row['spam_probability'] is None
        assert row['warning']


def test_unknown_features(models):
    for row in classify_message('qzxwvjkl', models):
        assert row['recognized_features'] == 0
        assert row['status'] == 'abstained'
        assert row['warning'] == 'No recognized features for this model.'


@pytest.mark.parametrize('message', ['meet after class', 'free prize claim'])
def test_normal_predictions(models, message):
    rows = classify_message(message, models)
    assert {row['model'] for row in rows} == {'baseline', 'proposed'}
    for row in rows:
        assert row['status'] == 'classified'
        assert row['recognized_features'] > 0
        assert row['prediction'] in {'ham', 'spam'}
        assert 0 <= row['spam_probability'] <= 1
        assert row['warning'] is None


def test_character_features_can_handle_unseen_word(models):
    # 'freeprize' is absent as a whole word, but has known character fragments.
    baseline, proposed = classify_message('freeprize', models)
    assert baseline['status'] == 'abstained'
    assert proposed['status'] == 'classified'
    assert proposed['recognized_features'] > 0


def test_numbers_symbols_do_not_crash(models):
    rows = classify_message('12345 @ # $', models)
    assert len(rows) == 2
    assert all(row['status'] in {'classified', 'abstained'} for row in rows)


def test_exit_command(models, monkeypatch, capsys):
    monkeypatch.setattr('builtins.input', lambda _: ':quit')
    interactive(models)
    assert 'Session ended.' in capsys.readouterr().out
