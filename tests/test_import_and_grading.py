"""Regression cases for shared Academy import and grading contracts."""
import json
import tempfile
import unittest
from pathlib import Path
from adaptive_ml_lab.personal.store import initialize, connect, command
from adaptive_ml_lab.personal.academy_upload import upload_academy, unpack_academy
from adaptive_ml_lab.personal.academy_service import _grade_objective
from test_academy_upload import bundle, rehash


class IntegrationGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        db = Path(self.tmp.name) / 'workspace.sqlite'
        initialize(db)
        self.c = connect(db)
        self.addCleanup(self.c.close)
        self.package = 'mastery.academy'

    def install(self, version=1, transform=None):
        return upload_academy(self.c, bundle(transform), self.package, version)

    def assert_unchanged(self):
        self.assertEqual(self.c.execute('SELECT count(*) FROM academy').fetchone()[0], 0)
        self.assertEqual(self.c.execute('SELECT count(*) FROM academy_answer_key').fetchone()[0], 0)
        self.assertEqual(self.c.execute('PRAGMA foreign_key_check').fetchall(), [])

    def edit_record(self, path_prefix, edit):
        def transform(files):
            name = next(k for k in files if k.startswith(path_prefix) and k.endswith('.json'))
            recs = json.loads(files[name]); edit(recs); files[name] = json.dumps(recs).encode(); rehash(files)
        return transform

    def test_duplicate_solution_id_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate solution ID'):
            self.install(transform=self.edit_record('solutions/', lambda r: r.append(dict(r[0]))))
        self.assert_unchanged()

    def test_question_solution_topic_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, 'metadata mismatch'):
            self.install(transform=self.edit_record('solutions/', lambda r: r[0].update(topic_id='X085')))
        self.assert_unchanged()

    def test_question_answer_key_field_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unexpected student question fields'):
            self.install(transform=self.edit_record('assessments/', lambda r: r[0].update(correct_answer='A')))
        self.assert_unchanged()

    def test_invalid_tolerance_rejected(self):
        def edit(r):
            next(s for s in r if s.get('numeric_tolerance') is not None)['numeric_tolerance'] = -1
        with self.assertRaisesRegex(ValueError, 'Invalid numeric tolerance'):
            self.install(transform=self.edit_record('solutions/', edit))
        self.assert_unchanged()

    def test_bad_choice_label_rejected(self):
        def edit(r):
            next(s for s in r if s['correct_answer'] in ('A','B','C','D'))['correct_answer'] = 'Z'
        with self.assertRaisesRegex(ValueError, 'Invalid choice answer'):
            self.install(transform=self.edit_record('solutions/', edit))
        self.assert_unchanged()

    def test_directory_update_cannot_hide_content(self):
        self.install()
        def shrink(f):
            name = next(k for k in f if k.startswith('lessons/json/') and any(x['topic_id']=='X001' for x in json.loads(f[k])))
            f[name] = json.dumps([x for x in json.loads(f[name]) if x['topic_id']!='X001']).encode()
            del f['lessons/markdown/mathematics/X001.md']
            m = json.loads(f['manifest.json']); m['completed_deliverables']['completed_lesson_count'] -= 1
            f['manifest.json'] = json.dumps(m).encode(); rehash(f)
        with unpack_academy(bundle(shrink)) as base:
            with self.assertRaisesRegex(ValueError, 'remove existing'):
                command(self.c, 'academy-sync', {'directory': str(base), 'package':self.package, 'version':2}, 'guard-sync-0001')
        self.assertEqual(self.c.execute('SELECT max(version) FROM academy').fetchone()[0], 1)

    def test_legacy_manifest_cannot_hide_structured_content(self):
        self.install()
        with self.assertRaisesRegex(ValueError, 'structured Academy update'):
            command(self.c,'academy', {'format':'mastery-academy/1','package':self.package,'version':2,'resources':[{'id':'test','topic':'X001','kind':'lesson','title':'Test','body':'Test'}]}, 'guard-legacy-001')
        self.assertEqual(self.c.execute('SELECT max(version) FROM academy').fetchone()[0], 1)

    def test_grade_exact_choice_not_arbitrary_prefix(self):
        choices=['A. First','B. Second']
        self.assertTrue(_grade_objective('debugging',' b ', 'B', None, choices))
        self.assertTrue(_grade_objective('debugging','B. Second','B',None,choices))
        for submitted in ['Banana','B. Wrong text','BLAH','A. First',True,{'answer':'B'}]:
            self.assertFalse(_grade_objective('debugging',submitted,'B',None,choices))
        self.assertFalse(_grade_objective('numerical',True,1,0))
        self.assertTrue(_grade_objective('numerical','1.01',1,.02))

    def test_cross_version_quiz_retakes_do_not_inflate_mastery(self):
        self.install()
        def quiz(version,key):
            return command(self.c,'quiz-submit',{'topic':'X042','package':self.package,'version':version,'answers':{'Q-X042-01':"D",'Q-X042-02':0.2687,'Q-X042-03':0.625}},key)
        self.assertTrue(quiz(1,'guard-quiz-0001')['eligible_for_mastery'])
        self.install(2)
        result=quiz(2,'guard-quiz-0002')
        self.assertFalse(result['eligible_for_mastery']); self.assertTrue(result['is_correlated_retry'])
        self.assertEqual(self.c.execute('SELECT count(*) FROM quiz_session').fetchone()[0],2)
        self.assertEqual(self.c.execute('SELECT count(*) FROM activity WHERE kind=\'attempt\' AND eligible=1').fetchone()[0],1)

if __name__=='__main__': unittest.main()
