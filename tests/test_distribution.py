"""Regression checks for the demonstration and fail-closed ZIP verification."""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from demo import demo
from verify_model_archive import verify_archive
from replay_models import compare


class DistributionTests(unittest.TestCase):
    def test_demo(self):
        self.assertEqual(demo(), [(0, 1), (1, 0)])

    def test_missing_model_cells(self):
        with self.assertRaisesRegex(ValueError, "Missing or unexpected"):
            compare("E6_emotions", "cal+assess|test", {}, {}, (.10,))

    def test_zip_inventory(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'models.zip'
            data = b'test artifact'
            expected = {'track/m0.npz': {'bytes': len(data), 'file_sha256': hashlib.sha256(data).hexdigest()}}
            def make_record():
                return {'size_bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'artifacts': 1}
            with ZipFile(path, 'w') as z:
                z.writestr('models/track/m0.npz', data)
            record = make_record()
            self.assertEqual(verify_archive(path, record, expected), 1)
            with ZipFile(path, 'a') as z:
                z.writestr('../unexpected', b'x')
            with self.assertRaises(ValueError):
                verify_archive(path, record, expected)
            with self.assertRaises(ValueError):
                verify_archive(path, make_record(), expected)
