import importlib, os, unittest
from data_generator import tiny_model, finite_diff
mod=importlib.import_module(os.getenv('LAB_TEST_TARGET','reference_solution'))

class TestMLP(unittest.TestCase):
    def test_forward_shape_and_value(self):
        x,w1,b1,w2,b2,target=tiny_model()
        out,h,z=mod.forward(x,w1,b1,w2,b2)
        self.assertEqual(len(h),2)
        self.assertAlmostEqual(out,2.5)
        self.assertEqual(z,[1.0,-2.0])
    def test_zero_gradient_through_inactive_relu(self):
        x,w1,b1,w2,b2,target=tiny_model()
        g=mod.gradients(x,w1,b1,w2,b2,target)
        self.assertEqual(g['b1'][1],0)
        self.assertEqual(g['w1'][1],[0,0])
    def test_finite_difference(self):
        x,w1,b1,w2,b2,target=tiny_model()
        g=mod.gradients(x,w1,b1,w2,b2,target)
        def loss_for(v):
            wi=[row[:] for row in w1];wi[0][0]=v
            p,_,_=mod.forward(x,wi,b1,w2,b2)
            return 0.5*(p-target)**2
        self.assertAlmostEqual(g['w1'][0][0],finite_diff(loss_for,w1[0][0]),places=6)

if __name__=='__main__':unittest.main()
