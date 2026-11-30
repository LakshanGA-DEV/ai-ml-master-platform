"""Record a real local UI session against a temporary synthetic learning profile."""
import contextlib
import tempfile
import threading
from pathlib import Path
from playwright.sync_api import sync_playwright
from adaptive_ml_lab.personal.server import make_server
from adaptive_ml_lab.personal.store import connect, command

OUT = Path(__file__).resolve().parents[1] / "docs" / "media"
OUT.mkdir(parents=True, exist_ok=True)

with tempfile.TemporaryDirectory(prefix="mastery-demo-") as temp:
    home = Path(temp)
    server = make_server(home)
    try:
        with contextlib.closing(connect(home / "workspace.sqlite")) as db:
            command(db, "academy-sync", {"package": "neon.academy", "version": 1},
                    "demo-academy-0001")
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            with sync_playwright() as p:
                browser = p.chromium.launch()
                context = browser.new_context(
                    viewport={"width": 1440, "height": 900},
                    record_video_dir=str(OUT / "_recording"),
                    record_video_size={"width": 1440, "height": 900},
                )
                page = context.new_page()
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(url, wait_until="networkidle", timeout=60000)
                for label, route, filename in [
                    ("Dashboard", "", "dashboard.png"),
                    ("My Learning", "#My%20Learning/X042", "learning.png"),
                    ("Assessments", "#Assessments/X042", "assessment.png"),
                    ("My Projects", "#My%20Projects", "projects.png"),
                ]:
                    if route:
                        page.evaluate("(hash) => { location.hash = hash; }", route)
                    title = page.locator(f'main[data-page="{label}"] h1.page-title')
                    title.wait_for(timeout=30000)
                    assert title.inner_text() == label
                    page.wait_for_timeout(2000)
                    page.screenshot(path=str(OUT / filename), animations="disabled")
                assert not errors, errors
                video = page.video
                context.close()
                video.save_as(str(OUT / "demo.webm"))
                browser.close()
        finally:
            server.shutdown()
            worker.join(timeout=5)
    finally:
        server.server_close()
        server.profile_lock.close()
