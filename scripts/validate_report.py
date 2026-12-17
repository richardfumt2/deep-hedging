"""Audit compiled PDF pagination, embedded fonts, citations, metadata and layout."""
from pathlib import Path
import argparse
import json
import re
import fitz
ROOT = Path(__file__).resolve().parents[1]


def validate(root=ROOT):
    root = Path(root)
    folder = root / 'paper'
    doc = fitz.open(folder / 'report.pdf')
    pages = [page.get_text() for page in doc]
    text = ' '.join(re.sub('-\\n', '', '\n'.join(pages)).split())
    aux = (folder / 'report.aux').read_text()
    log = (folder / 'report.log').read_text(errors='replace')
    label = re.search('\\\\newlabel\\{maintextend\\}\\{\\{[^}]*\\}\\{(\\d+)\\}', aux)
    if label is None:
        raise AssertionError('Missing maintextend label; compile twice before validation')
    main_pages = int(label.group(1))
    source = (folder / 'body.tex').read_text()
    references = (folder / 'references.tex').read_text()
    keys = set(re.findall('\\\\bibitem\\[[^\\]]*\\]\\{([^}]+)\\}', references))
    cited = set()
    for block in re.findall('\\\\cite[pt]?\\{([^}]+)\\}', source):
        cited.update((part.strip() for part in block.split(',')))
    fonts = {}
    for page in doc:
        for xref, extension, kind, name, *_ in page.get_fonts(full=True):
            fonts[name] = {'type': kind, 'embedded': bool(doc.extract_font(xref)[3])}
    expected_title = 'Risk-Aware Reinforcement Learning for Dynamic Put Option Hedging under Stochastic Market Regimes'
    first_page_text = ' '.join(pages[0].split())
    checks = {
        'project_title_on_first_page': expected_title in first_page_text,
        'project_title_metadata': ' '.join(doc.metadata['title'].split()) == expected_title,
        'main_text_at_most_five_pages': main_pages <= 5,
        'letter_paper': all((abs(p.rect.width - 612) < 0.1 and abs(p.rect.height - 792) < 0.1 for p in doc)),
        'author_and_uni_on_first_page': 'Dianhong Fu (df2919)' in pages[0],
        'author_metadata': doc.metadata['author'] == 'Dianhong Fu (df2919)',
        'references_after_main_text': 'References' in '\n'.join(pages[main_pages:]),
        'contributions_after_main_text': 'Statement of Contributions' in '\n'.join(pages[main_pages:]),
        'all_citations_defined_and_used': keys == cited and len(keys) == 5,
        'all_fonts_embedded': all((f['embedded'] for f in fonts.values())),
        'no_type3_fonts': all((f['type'] != 'Type3' for f in fonts.values())),
        'no_undefined_references': not re.search('(?:Citation|Reference).*undefined|There were undefined', log),
        'no_overfull_boxes': 'Overfull \\hbox' not in log and 'Overfull \\vbox' not in log,
        'icml_margin_checks_pass': 'has been altered' not in text,
        'standard_text_dimensions': 'textwidth=487.8225pt; textheight=650.43pt;' in log,
        'no_placeholder_text': not re.search('Your Name|Name1|AUTHORERR|TODO|TBD|REPLACE_ME', text),
        'synthetic_scope_explicit': 'All reported numerical results are synthetic' in text,
        'not_conference_publication': 'not a conference publication' in text
    }
    result = {
        'total_pages': len(doc),
        'main_text_pages': main_pages,
        'citation_keys': sorted(keys),
        'fonts': fonts,
        'checks': checks,
        'all_checks_passed': all(checks.values()),
        'style_provenance': 'ICML 2025 layout declarations recovered from public source; see paper/STYLE_PROVENANCE.md.'
    }
    (root / 'audit').mkdir(exist_ok=True, parents=True)
    (root / 'audit' / 'report_validation.json').write_text(json.dumps(result, indent=2) + '\n')
    if not result['all_checks_passed']:
        raise AssertionError('Report validation failed: ' + ', '.join((
            k for k,
            v in checks.items() if not v
        )))
    print(f'PDF checks passed: {main_pages} main-text pages, {len(doc)} total pages, {len(keys)} references.')
    return result
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    validate(parser.parse_args().root)
