"""ZIP upload tests against the bundled Academy; no student files or code execution."""
import io
import hashlib
import json
from pathlib import Path
import stat
import tempfile
import threading
import unittest
import urllib.request
import urllib.error
import uuid
import zipfile
from unittest.mock import patch

from adaptive_ml_lab.personal.academy_upload import upload_academy
from adaptive_ml_lab.personal.server import make_server
from adaptive_ml_lab.personal.store import ROOT, connect, initialize, command


def bundle(transform=None):
    base = ROOT / 'academy_content'
    files = {p.relative_to(base).as_posix(): p.read_bytes() for p in base.rglob('*')
             if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc' and p.name != '.DS_Store'}
    if transform:
        transform(files)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            z.writestr('academy/' + k, v)
    stream.seek(0)
    return stream


def rehash(files):
    manifest = json.loads(files['manifest.json'])
    manifest['file_checksums_sha256'] = {k: hashlib.sha256(v).hexdigest() for k, v in files.items() if k != 'manifest.json'}
    files['manifest.json'] = json.dumps(manifest).encode()


class UploadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = bundle().getvalue()
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.db = self.home / 'workspace.sqlite'
        initialize(self.db)
        self.c = connect(self.db)
    def tearDown(self):
        self.c.close(); self.tmp.cleanup()
    def upload(self, version=1, preview=False, stream=None):
        return upload_academy(self.c, stream or io.BytesIO(self.data), 'mastery.academy', version, preview)
    def versions(self):
        return [r[0] for r in self.c.execute('SELECT version FROM academy ORDER BY version')]
    def test_preview_rolls_back_and_install_is_idempotent(self):
        result = self.upload(preview=True)
        self.assertTrue(result['preview']); self.assertGreater(result['lessons'], 0)
        self.assertEqual(self.versions(), [])
        self.assertEqual(self.c.execute('SELECT count(*) FROM academy_answer_key').fetchone()[0], 0)
        self.assertEqual(self.upload()['status'], 'imported')
        self.assertEqual(self.upload()['status'], 'already_imported')
        self.assertEqual(self.versions(), [1])
    def test_upgrade_preserves_history_and_old_questions(self):
        self.upload()
        command(self.c, 'note', {'topic':'X042','body':'retained note'}, 'note-upload-0001')
        before = [tuple(r) for r in self.c.execute('SELECT * FROM activity')]
        old = self.c.execute('SELECT count(*) FROM academy_question WHERE version=1').fetchone()[0]
        self.upload(2)
        self.assertEqual(self.versions(), [1,2]); self.assertEqual(before, [tuple(r) for r in self.c.execute('SELECT * FROM activity')])
        self.assertEqual(old,self.c.execute('SELECT count(*) FROM academy_question WHERE version=1').fetchone()[0]); self.assertEqual(self.c.execute('PRAGMA foreign_key_check').fetchall(), [])
    def test_bad_hash_rolls_back(self):
        def corrupt(f): f['lessons/markdown/mathematics/X001.md'] += b'\nchanged'
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'): self.upload(stream=bundle(corrupt))
        self.assertEqual(self.versions(), [])
    def test_false_manifest_counts_rejected(self):
        def corrupt(f):
            m=json.loads(f['manifest.json']); m['completed_deliverables']['completed_lesson_count'] += 1; f['manifest.json']=json.dumps(m).encode()
        with self.assertRaisesRegex(ValueError, 'inventory mismatch'): self.upload(stream=bundle(corrupt))
        self.assertEqual(self.versions(), [])
    def test_changed_catalog_rejected_even_with_hashes(self):
        def corrupt(f):
            f['catalog/topics_400.csv']=f['catalog/topics_400.csv'].replace(b'What AI, ML and DL each mean', b'Changed title'); rehash(f)
        with self.assertRaisesRegex(ValueError, 'catalog does not match'): self.upload(stream=bundle(corrupt))
        self.assertEqual(self.versions(), [])
    def test_cumulative_coverage_loss_rejected(self):
        self.upload()
        def shrink(f):
            name=next(k for k in f if k.startswith('lessons/json/') and any(x['topic_id']=='X001' for x in json.loads(f[k])))
            f[name]=json.dumps([x for x in json.loads(f[name]) if x['topic_id']!='X001']).encode()
            del f['lessons/markdown/mathematics/X001.md']
            m=json.loads(f['manifest.json']); m['completed_deliverables']['completed_lesson_count']-=1; f['manifest.json']=json.dumps(m).encode(); rehash(f)
        with self.assertRaisesRegex(ValueError, 'remove existing'): self.upload(2,stream=bundle(shrink))
        self.assertEqual(self.versions(), [1])
    def test_existing_version_conflict_rejected(self):
        self.upload()
        def alter(f): f['lessons/markdown/mathematics/X001.md'] += b'\nrevised'; rehash(f)
        with self.assertRaisesRegex(ValueError, 'conflicts'): self.upload(stream=bundle(alter))
        self.assertEqual(self.versions(), [1])
    def test_traversal_duplicate_symlink_and_non_zip_rejected(self):
        for entries in [[('../escape.txt',b'x')],[('academy/x',b'x'),('academy/X',b'y')]]:
            with self.subTest(entries=entries):
                stream=io.BytesIO()
                with zipfile.ZipFile(stream,'w') as z:
                    for k,v in entries: z.writestr(k,v)
                stream.seek(0)
                with self.assertRaises(ValueError): self.upload(stream=stream)
        stream=io.BytesIO(); info=zipfile.ZipInfo('academy/link'); info.create_system=3; info.external_attr=(stat.S_IFLNK|0o777)<<16
        with zipfile.ZipFile(stream,'w') as z: z.writestr(info,b'../../bad')
        stream.seek(0)
        with self.assertRaisesRegex(ValueError,'entry type'): self.upload(stream=stream)
        with self.assertRaisesRegex(ValueError,'Invalid or unsupported'): self.upload(stream=io.BytesIO(b'not a zip'))
        self.assertEqual(self.versions(), [])
    def test_expanded_size_limit(self):
        with patch('adaptive_ml_lab.personal.academy_upload.MAX_EXPANDED_BYTES', 10):
            with self.assertRaisesRegex(ValueError, 'expanded size'): self.upload()
        self.assertEqual(self.versions(), [])
    def test_live_http_preview_install_and_csrf(self):
        srv=make_server(self.home); t=threading.Thread(target=srv.serve_forever,daemon=True); t.start()
        base=f'http://127.0.0.1:{srv.server_port}'
        try:
            with urllib.request.urlopen(base+'/api/state') as r: token=json.load(r)['token']
            def post(mode, csrf):
                b=uuid.uuid4().hex; chunks=[]
                for k,v in [('mode',mode),('package','mastery.academy'),('version','1')]:
                    chunks.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
                chunks.append(f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="academy.zip"\r\nContent-Type: application/zip\r\n\r\n'.encode()+self.data+b'\r\n')
                chunks.append(f'--{b}--\r\n'.encode())
                req=urllib.request.Request(base+'/api/academy-zip',data=b''.join(chunks),headers={'Content-Type':f'multipart/form-data; boundary={b}','Origin':base,'X-CSRF-Token':csrf})
                with urllib.request.urlopen(req,timeout=15) as r: return json.load(r)
            with self.assertRaises(urllib.error.HTTPError) as e: post('install','wrong')
            self.assertEqual(e.exception.code,403)
            self.assertTrue(post('preview',token)['preview']); self.assertEqual(self.versions(),[])
            self.assertEqual(post('install',token)['status'],'imported'); self.assertEqual(self.versions(),[1])
        finally:
            srv.shutdown(); srv.server_close(); srv.profile_lock.close(); t.join(timeout=3)

if __name__=='__main__': unittest.main()
