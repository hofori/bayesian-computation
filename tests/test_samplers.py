import numpy as np
from samplers import log_target,sample

def test_symmetry():
    x=np.linspace(-10,10,101);np.testing.assert_allclose(log_target(x),log_target(-x))

def test_reproducibility_and_budget():
    a,d=sample(300,50,seed=9);b,_=sample(300,50,seed=9);assert np.array_equal(a,b) and len(a)==250 and d['proposal_evaluations']==1200;assert all(0<=x<=1 for x in d['swap_acceptance'])
