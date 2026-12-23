import unittest,os,importlib,math
m=importlib.import_module('starter' if os.getenv('LAB_TEST_TARGET')=='starter' else 'reference_solution')
class GradientTests(unittest.TestCase):
    def test_vanishing_and_exploding(self):
        self.assertAlmostEqual(m.chain_input_gradient([.5]*10),1/1024)
        self.assertAlmostEqual(m.chain_input_gradient([2.]*10),1024)
    def test_forward_and_central_gradient(self):
        weights=[1.2,.7,3.0]
        f=lambda x:m.chain_output(x,weights)
        self.assertAlmostEqual(m.central_difference(f,2.),m.chain_input_gradient(weights),places=7)
    def test_global_clip(self):
        clipped=m.clip_global_norm([3.,4.],2)
        self.assertAlmostEqual(clipped[0],1.2)
        self.assertAlmostEqual(clipped[1],1.6)
    def test_preserve_small_and_zero_gradients(self):
        self.assertEqual(m.clip_global_norm([0.,0.],1),[0.,0.])
        self.assertEqual(m.clip_global_norm([.1,.2],1),[.1,.2])
    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):m.clip_global_norm([3.],0)

