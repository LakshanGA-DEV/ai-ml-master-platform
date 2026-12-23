import os,unittest,importlib
m=importlib.import_module('starter' if os.getenv('LAB_TEST_TARGET')=='starter' else 'reference_solution')
class BPETests(unittest.TestCase):
 def test_pair_count(self):self.assertEqual(m.pair_counts([list('aba')])[('a','b')],1)
 def test_merges_nonoverlap(self):self.assertEqual(m.merge_once(list('aaaa'),('a','a')),['aa','aa'])
 def test_corpus_does_not_join_words(self):self.assertNotIn(('b','c'),m.pair_counts([list('ab'),list('cd')]))
 def test_encoding_given_merges(self):self.assertEqual(m.encode_word('low',[('l','o'),('lo','w')]),['low'])
 def test_decode(self):self.assertEqual(m.decode_word(['lo','w']),'low')
 def test_train_deterministic(self):
  corpus=['low','lower','lowest','lower']
  self.assertEqual(m.train_bpe(corpus,5),m.train_bpe(corpus,5))
 def test_roundtrip(self):
  merges=m.train_bpe(['low','lower','lowest'],8)
  for w in ['low','lower','lowest','unknown','naïve']:
   self.assertEqual(m.decode_word(m.encode_word(w,merges)),w)
 def test_zero_merges(self):self.assertEqual(m.encode_word('hi',m.train_bpe(['hi'],0)),['h','i'])
 def test_bad_merges(self):
  with self.assertRaises(ValueError):m.train_bpe(['hello'],-1)
if __name__=='__main__':unittest.main()
