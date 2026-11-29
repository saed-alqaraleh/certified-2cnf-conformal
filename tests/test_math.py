import itertools,sys,tempfile,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src import quadratic as q, evaluation as e
class MathTests(unittest.TestCase):
 def test_frozen_math(self):self.assertTrue(all(x=='PASS' for x in q.test_math().values()))
 def test_full_synthetic_pipeline(self):
  with tempfile.TemporaryDirectory() as w:self.assertTrue(e.stage_selftest(w,q)['PASS'])
 def test_exact_closure_and_nesting(self):
  rng=np.random.default_rng(20261124)
  for n in range(2,8):
   y=np.array(list(itertools.product((0,1),repeat=n)));J,K=np.triu_indices(n,1)
   for _ in range(12):
    u=rng.normal(size=n);w=np.triu(rng.normal(size=(n,n)),1);w=w+w.T;B=q.compute_all_clamped_roof_dual_bounds(u,w);Q=B.max();scores=y@u+0.5*np.einsum('ni,ij,nj->n',y,w,y);D=Q-B;DU=Q-e.unary_bound_table(B);prev=np.zeros(len(y),bool)
    for tau in [-np.inf,0.,.5,2.,np.inf]:
     U=DU<=tau;P=(D<=tau)|np.eye(n,dtype=bool)[:,:,None,None];sat,tu,tp=q.tarjan_2sat_closure(n,U,P);actual=e.members(y,tu,tp);raw=e.members(y,U,P)
     self.assertTrue(np.array_equal(raw,actual));self.assertEqual(sat,bool(raw.any()));self.assertTrue(np.all(actual|~prev));self.assertTrue(np.all(actual|~((Q-scores)<=tau-1e-10)));prev=actual
     if sat:
      for j in range(n):
       for a in (0,1):self.assertEqual(bool(tu[j,a]),bool(np.any(actual&(y[:,j]==a))))
      for j,k in zip(J,K):
       for a,b in itertools.product((0,1),repeat=2):self.assertEqual(bool(tp[j,k,a,b]),bool(np.any(actual&(y[:,j]==a)&(y[:,k]==b))))
 def test_calibration_edges(self):
  self.assertTrue(np.isposinf(q.calibrate_cluster_quantile([np.array([0.])],.1)))
  self.assertEqual(q.calibrate_cluster_quantile([np.array([0.,0.]),np.array([1.]),np.array([1.,np.inf])],.5),1.)
if __name__=='__main__':unittest.main()
