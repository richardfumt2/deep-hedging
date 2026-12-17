from pathlib import Path
import json
import re
import torch
import hedger
from hedger.config import Config
ROOT = Path(__file__).resolve().parents[1]
TITLE = 'Risk-Aware Reinforcement Learning for Dynamic Put Option Hedging under Stochastic Market Regimes'


def test_distribution_name_and_version_match_import_package():
    text = (ROOT / 'pyproject.toml').read_text()
    assert 'name = "option-variance-hedger"' in text
    assert 'option-hedger = "hedger.cli:main"' in text
    assert re.search('^version = "([^"]+)"', text, re.M).group(1) == hedger.__version__ == '1.3.0'


def test_paper_title_author_and_generic_scope():
    report = (ROOT / 'paper/report.tex').read_text()
    body = (ROOT / 'paper/body.tex').read_text()
    normalized = report.replace('\\texorpdfstring{\\\\}{ }', ' ')
    assert '\\icmltitle{' + TITLE + '}' in normalized
    assert '\\icmlauthor{Dianhong Fu (df2919)}' in report
    assert 'All reported numerical results are synthetic' in body
    assert 'generic underlying stock' in body
    assert 'not calibrated to any traded asset' in body


def test_all_checkpoint_descriptions_are_generic_synthetic():
    paths = sorted((ROOT / 'checkpoints').glob('*.pt'))
    assert len(paths) == 12
    for path in paths:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        assert checkpoint['training_data'] == 'SYNTHETIC; generic underlying, not calibrated to any traded asset'
    manifest = json.loads((ROOT / 'results/experiment_manifest.json').read_text())
    assert manifest['data_status'] == 'All experiments in this directory are synthetic; no empirical stock or option data are used.'


def test_notebook_and_documentation_share_the_project_title():
    notebook = json.loads((ROOT / 'notebooks/Project_Demo.ipynb').read_text())
    source = '\n'.join((''.join(cell['source']) for cell in notebook['cells']))
    assert TITLE in source
    assert 'no real-stock or option-market data are used' in source
    assert 'Dianhong Fu (df2919)' in source
    assert TITLE in (ROOT / 'README.md').read_text()


def test_executed_scientific_configuration_is_preserved():
    expected = Config.load(ROOT / 'configs/default.json')
    executed = Config.load(ROOT / 'results/executed_config.json')
    assert expected == executed
    assert expected.spot == expected.strike == 100.0
    assert expected.steps == 20
    assert expected.option_position == 1
    assert expected.updates == 400
    assert expected.test_paths == 10000


def test_contribution_uses_the_requested_ai_sentence():
    source = (ROOT / 'paper/references.tex').read_text()
    statement = source.split('\\section*{Statement of Contributions}', 1)[1]
    expected = 'The code, executed simulation experiments, analysis, verification scripts, and manuscript were revised with AI assistance.'
    assert expected in statement
    assert statement.count('AI') == 1
    assert 'prepared and revised' not in statement
    assert 'unaided' not in statement


def test_five_research_themes_are_explicit():
    body = (ROOT / 'paper/body.tex').read_text()
    for phrase in [
        'geometric Brownian motion',
        'high-volatility',
        'jump',
        'long put',
        'neural',
        'transaction costs',
        'static',
        'no-trade band',
        'terminal P'
    ]:
        assert phrase in body
    overview = (ROOT / 'docs/PROJECT_OVERVIEW.md').read_text()
    for heading in ['Environment', 'Agent', 'Objective', 'Baselines', 'Experiments']:
        assert heading in overview
