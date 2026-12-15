"""Real lightweight subprocesses exercise the A06 resource supervisor."""
import importlib
import importlib.util
import json
import os
import sys
import time

import pytest


def supervisor():
    return importlib.import_module('scripts.analysis.supervise_demand_mix')


def test_supervisor_module_exists():
    assert importlib.util.find_spec('scripts.analysis.supervise_demand_mix') is not None


def test_real_child_success_persists_exit_and_samples(tmp_path):
    mod = supervisor()
    out = tmp_path/'job'
    result = mod.supervise([sys.executable, '-c', "print('real child completed')"],
                            cwd=tmp_path, output=out, sample_seconds=.02,
                            min_available_bytes=0, min_disk_bytes=0)
    assert result['status'] == 'completed' and result['exit_code'] == 0
    assert 'real child completed' in (out/'child.log').read_text()
    assert json.loads((out/'status.json').read_text()) == result
    assert (out/'samples.jsonl').read_text().strip()
    with pytest.raises(FileExistsError):
        mod.supervise([sys.executable, '-c', 'raise SystemExit(0)'], cwd=tmp_path, output=out)


def test_child_error_never_becomes_completed(tmp_path):
    result = supervisor().supervise([sys.executable, '-c', 'raise SystemExit(7)'],
                                   cwd=tmp_path, output=tmp_path/'job', sample_seconds=.02,
                                   min_available_bytes=0, min_disk_bytes=0)
    assert result['status'] == 'failed' and result['exit_code'] == 7


def test_memory_floor_terminates_owned_group_with_bounded_deadline(tmp_path):
    values = iter([10**12, 10**12, 0])
    def resources():
        return dict(mem_available_bytes=next(values, 0), swap_used_bytes=0, disk_free_bytes=10**12)
    result = supervisor().supervise([sys.executable, '-c', 'import time; time.sleep(60)'],
                                   cwd=tmp_path, output=tmp_path/'job', sample_seconds=.02,
                                   min_available_bytes=1000, min_disk_bytes=0,
                                   resource_probe=resources)
    assert result['status'] == 'failed' and result['failure'] == 'available_memory_floor'
    assert result['elapsed_seconds'] < 10
    with pytest.raises(ProcessLookupError):
        os.kill(result['child_pid'], 0)


def test_low_resources_refuse_dispatch_before_child(tmp_path):
    with pytest.raises(RuntimeError, match='resource'):
        supervisor().supervise([sys.executable, '-c', "open('must_not_exist','w').write('x')"],
                               cwd=tmp_path, output=tmp_path/'job', min_available_bytes=1000,
                               resource_probe=lambda: dict(mem_available_bytes=0, disk_free_bytes=10**12))
    assert not (tmp_path/'must_not_exist').exists()


@pytest.mark.parametrize('exit_code', [0, 7])
def test_exited_coordinator_cannot_leave_live_descendants(tmp_path, exit_code):
    mod = supervisor()
    command = [sys.executable, '-c',
               "import subprocess,sys; from pathlib import Path; "
               "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
               "Path('descendant.pid').write_text(str(child.pid)); "
               f"raise SystemExit({exit_code})"]
    try:
        result = mod.supervise(command, cwd=tmp_path, output=tmp_path/'job',
                               sample_seconds=.02, min_available_bytes=0, min_disk_bytes=0)
        assert result['status'] == 'failed'
        assert result['failure'] == 'orphaned_descendants'
        deadline = time.monotonic()+2
        while True:
            live = [row for row in mod.owned_processes(result['child_pid'])
                    if row['state'] not in {'Z', 'X'}]
            if not live or time.monotonic() >= deadline:
                break
            time.sleep(.01)
        assert not live
    finally:
        marker = tmp_path/'descendant.pid'
        if marker.exists():
            try:
                os.kill(int(marker.read_text()), 9)
            except ProcessLookupError:
                pass
