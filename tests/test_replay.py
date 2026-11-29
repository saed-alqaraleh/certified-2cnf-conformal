import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
import hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from replay_checkpoints import holm,close
from verify_integrity import verify
from audit_privacy import audit
class VerificationTests(unittest.TestCase):
    def test_holm(self):
        self.assertEqual(holm({'a':.01,'b':.03,'c':.5}),{'a':.03,'b':.06,'c':.5})
    def test_numeric_failure(self):
        with self.assertRaises(ValueError): close(1,1.01,'deliberate mismatch')
    def test_integrity_fails_on_alteration_or_extra_file(self):
        with tempfile.TemporaryDirectory() as td:
            r=Path(td); f=r/'x.txt'; f.write_text('a'); (r/'SHA256SUMS.txt').write_text(hashlib.sha256(b'a').hexdigest()+'  x.txt\n')
            self.assertEqual(verify(r),1)
            f.write_text('b')
            with self.assertRaises(ValueError): verify(r)
            f.write_text('a'); (r/'extra.txt').touch()
            with self.assertRaises(ValueError): verify(r)
    def test_privacy_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            r=Path(td); (r/'x.txt').write_text('test'+'@'+'example.invalid')
            with self.assertRaises(ValueError): audit(r)
if __name__=='__main__': unittest.main()
