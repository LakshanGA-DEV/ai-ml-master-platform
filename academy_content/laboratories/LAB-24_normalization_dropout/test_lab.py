import unittest,os,importlib,math
m=importlib.import_module('starter' if os.getenv('LAB_TEST_TARGET')=='starter' else 'reference_solution')

class NormalizationTests(unittest.TestCase):
    def test_layer_norm_uses_row_statistics(self):
        y=m.layer_norm_rows([[1.,2.,3.],[10.,20.,30.]])
        for row in y: self.assertAlmostEqual(sum(row),0,places=8)
        self.assertAlmostEqual(y[0][0],-1/((2/3 +1e-5)**0.5),places=8)
        self.assertAlmostEqual(y[1][0],-10/((200/3 +1e-5)**0.5),places=8)
    def test_batch_norm_uses_feature_columns(self):
        y=m.batch_norm_features([[1.,10.],[3.,30.],[5.,50.]])
        self.assertAlmostEqual(sum(row[0] for row in y),0,places=8)
        self.assertAlmostEqual(sum(row[1] for row in y),0,places=8)
        self.assertAlmostEqual(y[0][0],-2/((8/3+1e-5)**0.5),places=8)
        self.assertAlmostEqual(y[0][1],-20/((800/3+1e-5)**0.5),places=8)
    def test_dropout_reproducibility_and_eval(self):
        x=[[2.,4.,6.],[1.,3.,5.]]
        y=m.inverted_dropout(x,p=.25,seed=5)
        self.assertEqual(y,m.inverted_dropout(x,p=.25,seed=5))
        self.assertTrue(all(z==0 or z==v/.75 for row,source in zip(y,x) for z,v in zip(row,source)))
        self.assertEqual(m.inverted_dropout(x,p=.25,seed=5,training=False),x)
    def test_constant_variance_no_nan(self):
        y=m.layer_norm_rows([[4.,4.,4.]])[0]
        self.assertTrue(all(math.isfinite(v) and v==0 for v in y))
    def test_invalid_dropout(self):
        with self.assertRaises(ValueError):m.inverted_dropout([[1.]],p=1.)

