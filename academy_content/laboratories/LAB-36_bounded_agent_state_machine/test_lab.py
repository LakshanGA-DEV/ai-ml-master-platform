import importlib,os,unittest
mod=importlib.import_module(os.getenv('LAB_TEST_TARGET','reference_solution'))

class TestWorkflow(unittest.TestCase):
    def setUp(self):
        self.calls=[]
        self.tools={
          'search':(lambda q:self.calls.append(('search',q)) or ['document'],False),
          'save':(lambda q:self.calls.append(('save',q)) or 'saved',True),
          'fail':(lambda q:1/0,False),
        }
    def test_read_only(self):
        r=mod.run([{'tool':'search','args':{'query':'variance'}}],self.tools)
        self.assertEqual(r['status'],'completed')
        self.assertEqual(self.calls,[('search','variance')])
    def test_approval_gate(self):
        r=mod.run([{'tool':'save','args':{'query':'note'}}],self.tools)
        self.assertEqual(r['status'],'rejected')
        self.assertEqual(self.calls,[])
        r=mod.run([{'tool':'save','args':{'query':'note'}}],self.tools,approvals=('save',))
        self.assertEqual(r['status'],'completed')
        self.assertEqual(self.calls,[('save','note')])
    def test_invalid_proposal(self):
        r=mod.run([{'tool':'unknown','args':{'query':'x'}}],self.tools)
        self.assertEqual(r['status'],'rejected')
        self.assertEqual(self.calls,[])
    def test_invalid_fields(self):
        r=mod.run([{'tool':'search','args':{'query':'x','admin':True}}],self.tools)
        self.assertEqual(r['status'],'rejected')
        self.assertEqual(self.calls,[])
    def test_bounded_budget(self):
        actions=[{'tool':'search','args':{'query':str(i)}} for i in range(5)]
        r=mod.run(actions,self.tools,max_steps=2)
        self.assertEqual(r['status'],'budget_exhausted')
        self.assertEqual(len(self.calls),2)
    def test_error_redaction(self):
        r=mod.run([{'tool':'fail','args':{'query':'x'}}],self.tools)
        self.assertEqual(r['status'],'tool_failed')
        self.assertNotIn('division',str(r))

if __name__=='__main__':unittest.main()
