"""A00 audits identity and provenance without running or rewriting simulations."""

import hashlib
import json

import pytest

from scripts.analysis import audit_jedc_provenance as audit


def test_inventory_excludes_comments_and_nested_inactive_branches():
    text = r"""% \begin{figure}\label{fig:comment}\end{figure}
\iffalse
\begin{figure}\label{fig:hidden}\end{figure}
\iftrue ignored \else ignored too \fi
\else
\begin{figure}
\begin{subfigure}{.5\linewidth}\includegraphics{x.pdf}\end{subfigure}
\includegraphics
[width=.5\linewidth]{y.png}
\caption{A 10\% change}\label{fig:active}
\end{figure}
\fi
\begin{longtable}{cc}\caption{Parameters}\label{tab:params}\\ 1&2\end{longtable}
"""
    objects = audit.inventory_tex(text)
    assert [(o['kind'], o['label'], o['assets']) for o in objects] == [
        ('figure', 'fig:active', ['x.pdf', 'y.png']),
        ('table', 'tab:params', []),
    ]
    assert objects[0]['line'] == 6
    assert r'10\%' in objects[0]['tex']


@pytest.mark.parametrize('text', [r'\iftrue missing end', r'\fi', r'\else',
                                  r'\ifdefined\foo x\fi', r'\input{other}',
                                  r'\begin{figure}\end{figure}',
                                  r'\begin{figure}\label{a}\end{table}'])
def test_inventory_fails_closed_on_unsupported_or_malformed_tex(text):
    with pytest.raises(ValueError):
        audit.inventory_tex(text)


def test_inventory_ignores_comment_environments():
    assert audit.inventory_tex(r'\begin{comment}\input{x}\end{comment}') == []


def _fixture(root):
    (root / 'paper').mkdir()
    (root / 'paper/main.tex').write_text(
        r'\begin{figure}\includegraphics{p.png}\label{fig:a}\end{figure}')
    (root / 'paper/p.png').write_bytes(b'original image bytes')
    (root / 'values.csv').write_text('value\n1\n')
    spec = {'manuscript': 'paper/main.tex', 'objects': [
        {'label': 'fig:a', 'status': 'graphics_only', 'numerical': ['values.csv'],
         'generators': [], 'configs': [], 'evidence': [], 'gaps': ['Historical code unknown']}],
        'freeze_extra': [], 'search_roots': []}
    return spec


def test_freeze_preserves_bytes_and_verifies_without_live_sources(tmp_path):
    spec = _fixture(tmp_path)
    out = tmp_path / 'baseline'
    audit.freeze_baseline(tmp_path, spec, out)
    manifest = json.loads((out / 'manifest.json').read_text())
    assert len(manifest['objects']) == 1
    assert manifest['objects'][0]['status'] == 'graphics_only'
    record = manifest['files']['paper/p.png']
    assert record['sha256'] == hashlib.sha256(b'original image bytes').hexdigest()
    assert (out / record['snapshot']).read_bytes() == b'original image bytes'
    (tmp_path / 'paper/p.png').unlink()
    assert audit.verify_baseline(out)['files_verified'] == 3
    with pytest.raises(FileExistsError):
        audit.freeze_baseline(tmp_path, spec, out)


def test_verification_detects_corrupt_snapshot(tmp_path):
    spec = _fixture(tmp_path)
    out = tmp_path / 'baseline'
    audit.freeze_baseline(tmp_path, spec, out)
    manifest = json.loads((out / 'manifest.json').read_text())
    (out / manifest['files']['values.csv']['snapshot']).write_text('changed')
    with pytest.raises(ValueError, match='hash'):
        audit.verify_baseline(out)


@pytest.mark.parametrize('mutation', ['missing_mapping', 'duplicate_mapping', 'full_claim', 'escape'])
def test_freeze_rejects_invalid_spec_before_writing(tmp_path, mutation):
    spec = _fixture(tmp_path)
    if mutation == 'missing_mapping':
        spec['objects'] = []
    elif mutation == 'duplicate_mapping':
        spec['objects'] *= 2
    elif mutation == 'full_claim':
        spec['objects'][0]['status'] = 'fully_reproducible'
    else:
        spec['freeze_extra'] = ['../outside']
    out = tmp_path / 'baseline'
    with pytest.raises(ValueError):
        audit.freeze_baseline(tmp_path, spec, out)
    assert not out.exists()


def test_missing_sources_are_explicit_and_not_fabricated(tmp_path):
    spec = _fixture(tmp_path)
    spec['objects'][0]['configs'] = ['missing.yml']
    audit.freeze_baseline(tmp_path, spec, tmp_path / 'baseline')
    manifest = json.loads((tmp_path / 'baseline/manifest.json').read_text())
    assert manifest['files']['missing.yml']['available'] is False
    assert manifest['files']['missing.yml']['sha256'] is None


def test_search_records_unavailable_root_without_global_absence_claim(tmp_path):
    spec = _fixture(tmp_path)
    spec['search_roots'] = [{'path': str(tmp_path / 'absent'), 'candidates': ['run/metadata.json']}]
    audit.freeze_baseline(tmp_path, spec, tmp_path / 'baseline')
    manifest = json.loads((tmp_path / 'baseline/manifest.json').read_text())
    assert manifest['search'][0]['available'] is False
    assert manifest['search_scope'] == 'documented_roots_only_not_global'


def test_retained_summary_check_preserves_original_path_and_rejects_changed_value(tmp_path):
    (tmp_path / 'summaries').mkdir()
    (tmp_path / 'summaries/dLVR_summary.csv').write_text(
        'cohort,block_time,n,mean,std,median,p2_5,p25,p75,p97_5\nactive,2,50,1,2,3,4,5,6,7\n')
    (tmp_path / 'values.csv').write_text(
        'fee_schedule,cohort,block_time,n,mean,std,median_R,p2_5,p25,p75,p97_5,source\n'
        'static,active,2,50,1,2,3,4,5,6,7,/old/summaries/dLVR_summary.csv\n')
    recipe = {'table': 'values.csv', 'source_marker': 'summaries/',
              'local_source_root': 'summaries', 'median_column': 'median_R'}
    result = audit.check_summary_lineage(tmp_path, recipe)
    assert result['rows_verified'] == 1
    assert result['sources'][0]['declared'] == '/old/summaries/dLVR_summary.csv'
    (tmp_path / 'summaries/dLVR_summary.csv').write_text(
        'cohort,block_time,n,mean,std,median,p2_5,p25,p75,p97_5\nactive,2,50,1,2,99,4,5,6,7\n')
    with pytest.raises(ValueError, match='median'):
        audit.check_summary_lineage(tmp_path, recipe)
