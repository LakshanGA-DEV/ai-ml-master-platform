import os,math,unittest,importlib
m=importlib.import_module('starter' if os.getenv('LAB_TEST_TARGET')=='starter' else 'reference_solution')
class AttentionTests(unittest.TestCase):
 def test_stable_softmax(self):
  p=m.stable_softmax([1000,1001]);self.assertAlmostEqual(sum(p),1);self.assertGreater(p[1],p[0])
 def test_mask_exact_zero(self):
  p=m.stable_softmax([10,10,10],[True,False,True]);self.assertEqual(p[1],0);self.assertAlmostEqual(sum(p),1)
 def test_all_masked_reject(self):
  with self.assertRaises(ValueError):m.stable_softmax([1],[False])
 def test_first_token_causal(self):
  out,att=m.attention([[1,0],[0,1]],[[1,0],[0,1]],[[2],[8]])
  self.assertEqual(out[0],[2]);self.assertEqual(att[0],[1,0])
 def test_future_value_invariance(self):
  q=k=[[1,0],[0,1]]
  o1,_=m.attention(q,k,[[2],[8]]);o2,_=m.attention(q,k,[[2],[999]])
  self.assertEqual(o1[0],o2[0])
 def test_padding_mask(self):
  out,weights=m.attention([[1,0],[0,1]],[[1,0],[0,1]],[[2],[8]],key_valid=[True,False])
  self.assertEqual(out,[[2],[2]]);self.assertEqual(weights[1][1],0)
 def test_unmasked_mix(self):
  _,weights=m.attention([[1,0]],[[1,0],[0,1]],[[2],[8]],causal=False)
  self.assertAlmostEqual(sum(weights[0]),1)
 def test_shape_reject(self):
  with self.assertRaises(ValueError):m.attention([[1,0]],[[1],[2]],[[1],[2]],causal=False)
 def test_residual(self):self.assertEqual(m.residual([1,2],[3,4]),[4,6])
 def test_norm(self):
  norm=m.layer_norm([1,3],eps=1e-12);self.assertAlmostEqual(norm[0],-1,places=6);self.assertAlmostEqual(norm[1],1,places=6)
if __name__=='__main__':unittest.main()
