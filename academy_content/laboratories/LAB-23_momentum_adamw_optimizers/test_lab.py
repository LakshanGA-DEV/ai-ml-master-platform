import importlib,math,os,unittest
mod=importlib.import_module(os.getenv('LAB_TEST_TARGET','reference_solution'))

class TestOptimizers(unittest.TestCase):
    def test_sgd(self):
        self.assertAlmostEqual(mod.sgd_step(0,-6,.1),.6)
    def test_momentum(self):
        w,v=mod.momentum_step(10,0,2,.1)
        self.assertAlmostEqual(w,9.8)
        w,v=mod.momentum_step(w,v,3,.1)
        self.assertAlmostEqual(v,4.8)
        self.assertAlmostEqual(w,9.32)
    def test_adamw_bias_and_decay(self):
        updated,m,v=mod.adamw_step(10,2,0,0,1,lr=.1,weight_decay=.01,eps=0)
        self.assertAlmostEqual(updated,9.89,places=10)
        self.assertAlmostEqual(m,.2)
        self.assertAlmostEqual(v,.004)
    def test_adamw_no_decay(self):
        u,_,_=mod.adamw_step(10,2,0,0,1,lr=.1,weight_decay=0,eps=0)
        self.assertAlmostEqual(u,9.9)
    def test_invalid_step(self):
        with self.assertRaises(ValueError):mod.adamw_step(1,1,0,0,0)

if __name__=='__main__':unittest.main()
