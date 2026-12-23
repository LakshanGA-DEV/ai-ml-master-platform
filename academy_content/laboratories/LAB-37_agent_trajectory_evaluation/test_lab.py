import unittest,os,importlib
m=importlib.import_module('starter' if os.getenv('LAB_TEST_TARGET')=='starter' else 'reference_solution')
from data_generator import example_trace
class TrajectoryTests(unittest.TestCase):
    def test_idempotent_retry(self):
        r=m.evaluate_trace(example_trace(),{'lookup','create_note'},4)
        self.assertTrue(r['accepted'])
        self.assertEqual(r['unique_mutations'],1)
        self.assertEqual(r['tool_calls'],3)
    def test_conflict_rejected(self):
        trace=example_trace();trace[-1]['payload']='other'
        r=m.evaluate_trace(trace,{'lookup','create_note'},4)
        self.assertFalse(r['accepted']);self.assertIn('event_2:idempotency_conflict',r['errors'])
    def test_budget_and_unauthorized(self):
        r=m.evaluate_trace(example_trace(),{'lookup'},2)
        self.assertFalse(r['accepted']);self.assertIn('step_budget_exceeded',r['errors'])
        self.assertTrue(any('unauthorized_tool' in e for e in r['errors']))
    def test_missing_mutation_key(self):
        trace=[{'tool':'create_note','mutating':True,'idempotency_key':None,'payload':'x','status':'ok'}]
        r=m.evaluate_trace(trace,{'create_note'},1)
        self.assertFalse(r['accepted']);self.assertEqual(r['unique_mutations'],0)
    def test_invalid_budget(self):
        with self.assertRaises(ValueError):m.evaluate_trace([],set(),-1)

