"""Execute the unchanged historical validator on a temporary copy of the result archive."""
import argparse
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def validate():
    p = ROOT/'reference/source/rd2cnf_validate_results.py'
    spec = importlib.util.spec_from_file_location('historical_validator', p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        for src, name in [(ROOT/'reference/development_results.json','dev_results.json'),
                          (ROOT/'reference/test_results.json','test_results.json'),
                          (ROOT/'configs/frozen_config.json','frozen_config.json'),
                          (ROOT/'reference/CONFIRM_LOCK.json','CONFIRM_LOCK.json')]:
            shutil.copyfile(src, out/name)
        rc = module.main(out, ROOT/'plans/RD2CNF_PhaseB_Frozen_Analysis_Plan.md', module.NLP_TRACKS)
        actual = json.loads((out/'ingestion_report.json').read_text())
        expected = json.loads((ROOT/'reference/ingestion_report.json').read_text())
        if rc or actual != expected:
            raise ValueError('Historical validator report differs from archived report')
    print('PASS: original ingestion report regenerated exactly')


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    validate()
