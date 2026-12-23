import os,unittest,math,importlib
m=importlib.import_module('starter' if os.environ.get('LAB_TEST_TARGET')=='starter' else 'reference_solution')
class SequenceTests(unittest.TestCase):
    def test_recurrent_unmasked(self):self.assertEqual(m.rnn_states([2,4],1,.5),[2.,5.])
    def test_mask_preserves_hidden(self):self.assertEqual(m.rnn_states([2,4],1,.5,mask=[True,False]),[2.,2.])
    def test_mask_length_error(self):
        with self.assertRaises(ValueError):m.rnn_states([1],1,1,mask=[])
    def test_gate(self):self.assertAlmostEqual(m.gru_update(4,10,.75),5.5)
    def test_bad_gate(self):
        with self.assertRaises(ValueError):m.gru_update(1,2,1.2)
    def test_masked_loss(self):self.assertEqual(m.masked_mse([2,100,4],[1,0,4],[True,False,True]),.5)
    def test_empty_mask(self):
        with self.assertRaises(ValueError):m.masked_mse([1],[1],[False])
    def test_clip(self):
        out=m.clip_global_norm([3,4],2)
        self.assertAlmostEqual(out[0],1.2);self.assertAlmostEqual(out[1],1.6)
    def test_no_clip(self):self.assertEqual(m.clip_global_norm([1,2],10),[1,2])
    def test_zero(self):self.assertEqual(m.clip_global_norm([0,0],2),[0.,0.])
if __name__=='__main__':unittest.main()
