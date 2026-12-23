import unittest,os,importlib
m=importlib.import_module('starter' if os.getenv('LAB_TEST_TARGET')=='starter' else 'reference_solution')
class ConvTests(unittest.TestCase):
    def test_simple_correlation(self):
        img=[[1,2,3],[4,5,6],[7,8,9]]
        k=[[1,0],[0,-1]]
        self.assertEqual(m.conv2d(img,k),[[-4,-4],[-4,-4]])
    def test_padding_stride_shape(self):
        img=[[1.]*7 for _ in range(7)]
        out=m.conv2d(img,[[1.]*3 for _ in range(3)],stride=2,padding=1)
        self.assertEqual([len(out),len(out[0])],[4,4])
        self.assertEqual(out[1][1],9)
    def test_max_pool(self):
        self.assertEqual(m.max_pool2d([[1,4,2,8],[3,2,9,1],[7,4,1,2],[5,3,4,6]]),[[4,9],[7,6]])
    def test_input_rejection(self):
        for fn in (lambda:m.conv2d([[1,2],[3]],[[1]]),lambda:m.conv2d([[1]],[[1]],stride=0),lambda:m.max_pool2d([[1]],size=2)):
            with self.assertRaises(ValueError):fn()
    def test_padding_values(self):
        self.assertEqual(m.conv2d([[2]],[[1,1],[1,1]],padding=1),[[2,2],[2,2]])

