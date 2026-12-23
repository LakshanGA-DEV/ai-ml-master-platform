import os, importlib, unittest
from data_generator import finite_difference, seeded_points
Value=importlib.import_module(os.getenv('LAB_TEST_TARGET','reference_solution')).Value

class TestAutograd(unittest.TestCase):
    def test_shared_leaf(self):
        x=Value(2)
        f=x*x+3*x+1
        self.assertAlmostEqual(f.data,11)
        f.backward()
        self.assertAlmostEqual(x.grad,7)
    def test_relu_path(self):
        a=Value(-2)
        b=(a.relu()*3)
        b.backward()
        self.assertEqual(a.grad,0)
        p=Value(2)
        (p.relu()*4).backward()
        self.assertEqual(p.grad,4)
    def test_numerical_gradients(self):
        for v in seeded_points():
            x=Value(v)
            f=x*x+3*x+1
            f.backward()
            self.assertAlmostEqual(x.grad,finite_difference(lambda a:a*a+3*a+1,v),places=6)

if __name__=='__main__': unittest.main()
