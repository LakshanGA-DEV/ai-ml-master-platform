import os,unittest,importlib,math
m=importlib.import_module('starter' if os.getenv('LAB_TEST_TARGET')=='starter' else 'reference_solution')
class PositionalTests(unittest.TestCase):
 def test_zero_pos(self):self.assertEqual(m.sinusoidal_position(0,2),[0.,1.])
 def test_shape(self):self.assertEqual(len(m.sinusoidal_position(3,8)),8)
 def test_bad_width(self):
  with self.assertRaises(ValueError):m.sinusoidal_position(0,3)
 def test_bad_pos(self):
  with self.assertRaises(ValueError):m.rope_rotate([1,0],-1)
 def test_rope_zero(self):self.assertEqual(m.rope_rotate([3,4],0),[3.,4.])
 def test_norm(self):
  x=[1.,2.,3.,4.];self.assertAlmostEqual(m.norm_sq(x),m.norm_sq(m.rope_rotate(x,9)),places=9)
 def test_relative_position(self):
  x=[1.,2.,-3.,4.];y=[2.,1.,2.,1.]
  self.assertAlmostEqual(m.dot(m.rope_rotate(x,7),m.rope_rotate(y,2)),m.dot(m.rope_rotate(x,5),y),places=8)
 def test_orthogonality(self):
  self.assertAlmostEqual(m.dot(m.rope_rotate([1.,0.],math.pi/2),[1.,0.]),0,places=8)
 def test_bad_dot(self):
  with self.assertRaises(ValueError):m.dot([1],[1,2])
if __name__=='__main__':unittest.main()
