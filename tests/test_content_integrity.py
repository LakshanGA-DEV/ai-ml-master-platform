"""Academy integrity, browser assets, and safe renderer."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
import urllib.request
from contextlib import closing
from pathlib import Path

from adaptive_ml_lab.personal.academy_service import (
    import_academy_directory,
    safe_academy_file,
    verify_academy_integrity,
)
from adaptive_ml_lab.personal.server import make_server
from adaptive_ml_lab.personal.store import ROOT, connect, initialize


ACADEMY = ROOT / "academy_content"
STATIC = ROOT / "src/adaptive_ml_lab/personal/static"


class AcademyIntegrityHardeningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.db = self.dir / "learner.sqlite"
        initialize(self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def clone_academy(self):
        target = self.dir / "academy"
        shutil.copytree(ACADEMY, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
        return target

    def assert_no_partial_import(self, academy):
        with closing(connect(self.db)) as c:
            with self.assertRaises((ValueError, KeyError, TypeError, RuntimeError)):
                with c:
                    import_academy_directory(c, academy, package="demo.test", version=1)
            self.assertEqual(c.execute("SELECT count(*) FROM academy WHERE package='demo.test'").fetchone()[0], 0)
            self.assertEqual(c.execute("SELECT count(*) FROM resource WHERE package='demo.test'").fetchone()[0], 0)

    def test_published_academy_manifest_passes_exact_file_check(self):
        published = verify_academy_integrity(ACADEMY)
        self.assertGreater(len(published["file_checksums_sha256"]), 0)
        self.assertEqual(len(published["file_checksums_sha256"]), sum(1 for p in ACADEMY.rglob("*") if p.is_file() and p.name != "manifest.json" and "__pycache__" not in p.parts and p.suffix != ".pyc"))

    def test_tampered_published_lesson_rejected_before_import(self):
        academy = self.clone_academy()
        path = academy / "lessons/markdown/mathematics/X001.md"
        path.write_text(path.read_text(encoding="utf-8") + "\nCORRUPTION", encoding="utf-8")
        self.assert_no_partial_import(academy)

    def test_missing_or_extra_academy_file_rejected(self):
        academy = self.clone_academy()
        (academy / "injected-extra.txt").write_text("injected")
        self.assert_no_partial_import(academy)

    def test_untrusted_index_path_rejected_even_if_hashes_recomputed(self):
        academy = self.clone_academy()
        p = academy / "capstones/capstones_index.json"
        idx = json.loads(p.read_text(encoding="utf-8"))
        idx[0]["markdown_path"] = "../../other-user-file.txt"
        p.write_text(json.dumps(idx), encoding="utf-8")
        import hashlib
        manifest = academy / "manifest.json"
        m = json.loads(manifest.read_text(encoding="utf-8"))
        m["file_checksums_sha256"]["capstones/capstones_index.json"] = hashlib.sha256(p.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(m), encoding="utf-8")
        self.assert_no_partial_import(academy)

    def test_explicit_safe_reference_validation(self):
        with self.assertRaises((ValueError, RuntimeError)):
            safe_academy_file(ACADEMY, "../../Macintosh HD/private.txt")


class FrontendSafetyTests(unittest.TestCase):
    def test_offline_vendor_assets_present_and_render_with_no_network_needed(self):
        self.assertTrue((STATIC / "vendor/tex-svg.js").is_file())
        self.assertGreater((STATIC / "vendor/tex-svg.js").stat().st_size, 1000000)
        self.assertTrue((ROOT / "licenses/MathJax-LICENSE.txt").is_file())
        html = (STATIC / "index.html").read_text()
        self.assertIn('src="/lesson_renderer.js"', html)
        self.assertIn('src="/vendor/tex-svg.js"', html)
        self.assertNotIn("https://", html)

    def test_safe_markdown_and_code_rendering_in_node(self):
        code = r'''
const assert=require('node:assert/strict');
const r=require(process.argv[1]);
const malicious='<img src=x onerror="alert(1)">';
const md='# Header\n\n**bold** and *italic* and `x<3`\n\n- One\n- Two\n\n```python\ndef f(x):\n  return x + 1\n```\n\n$$\\frac{x}{y}$$\n\n' + malicious;
const html=r.renderMarkdown(md);
assert(html.includes('<h2>Header</h2>'));
assert(html.includes('<strong>bold</strong>'));
assert(html.includes('<em>italic</em>'));
assert(html.includes('<ul><li>One</li><li>Two</li></ul>'));
assert(html.includes('<span class="tok-keyword">def</span>'));
assert(html.includes('\\[\\frac{x}{y}\\]'));
assert(html.includes('&lt;img'));
assert(!html.includes('<img'));
assert(!html.includes('onerror="'));
for(const bad of ['<script>alert(1)</script>', '<svg onload=alert(1)>', '<a href="javascript:alert(1)">']) {
  const body=r.renderMarkdown(bad);
  assert(!body.includes(bad));
}
console.log('renderer checks passed');
'''
        result = subprocess.run(
            ["node", "-e", code, str(STATIC / "lesson_renderer.js")],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_static_assets_have_csp_and_restricted_asset_allowlist(self):
        with tempfile.TemporaryDirectory() as d:
            server = make_server(Path(d), port=0)
            import threading
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                for asset in ("lesson_renderer.js", "mathjax-config.js", "vendor/tex-svg.js"):
                    with urllib.request.urlopen(url + "/" + asset, timeout=8) as response:
                        body = response.read()
                        self.assertGreater(len(body), 20)
                        csp = response.headers["Content-Security-Policy"]
                        self.assertIn("script-src 'self'", csp)
                        self.assertIn("style-src-attr 'unsafe-inline'", csp)
            finally:
                server.shutdown()
                server.server_close()
                server.profile_lock.close()
                thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
