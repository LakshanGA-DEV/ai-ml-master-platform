"""Browser check of the real app, saving README screenshots to docs/media.

Uses a temporary profile filled with demo records. Personal data is never opened.
Run: python scripts/capture_demo.py   (needs: pip install playwright && playwright install chromium)
"""

import contextlib
import json
import tempfile
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

from adaptive_ml_lab.personal.server import make_server
from adaptive_ml_lab.personal.store import command, connect

OUT = Path(__file__).resolve().parents[1] / "docs" / "media"
STUDY_MINUTES = {0: 42, 1: 65, 2: 21, 3: 54, 4: 30, 6: 80, 9: 35, 11: 50, 15: 28, 19: 60}


def add_demo_records(database: Path) -> None:
    with contextlib.closing(connect(database)) as db:

        def run(action: str, **data: object) -> str:
            return command(db, action, data, str(uuid.uuid4()))

        for topic in ("M001", "M002", "X001", "D001", "A001"):
            run("status", topic=topic, status="completed")
        run("status", topic="X042", status="in-progress")
        for days_ago, minutes in STUDY_MINUTES.items():
            session = run("session", topic="M001", body="Demo study session")
            run("end", id=session)
            start = datetime.now(timezone.utc) - timedelta(days=days_ago, hours=2)
            with db:
                db.execute(
                    "UPDATE activity SET at=?, ended=? WHERE id=?",
                    (start.isoformat(), (start + timedelta(minutes=minutes)).isoformat(), session),
                )
        project = run("project", title="Demo image classifier", stack="Python, PyTorch", status="active")
        run("project", title="Demo demand forecast", stack="Python, NumPy", status="planned")
        milestone = run("milestone", project=project, title="Baseline model")
        task = run("task", project=project, title="Prepare dataset", milestone=milestone)
        run("task-status", project=project, id=task, done=True)
        run("task", project=project, title="Train and evaluate classifier", milestone=milestone)


def answer_quiz(page: Page, database: Path, topic: str) -> None:
    """Answer every question, getting the first one wrong on purpose."""
    with contextlib.closing(connect(database)) as db:
        questions = db.execute(
            "SELECT q.question_id, q.choices_json, q.grading_mode, k.correct_answer_json FROM academy_question q "
            "JOIN academy_answer_key k USING(package, version, question_id) WHERE q.topic=? ORDER BY 1",
            (topic,),
        ).fetchall()
    for index, (question, choices, mode, key) in enumerate(questions):
        answer = json.loads(key) if mode == "objective_auto" else "Demo written answer."
        if choices:
            if index == 0:
                answer = next(letter for letter in "ABCD" if letter != answer)
            page.check(f'input[name="ans__{question}"][value="{answer}"]')
        else:
            page.fill(f'[name="ans__{question}"]', str(answer))
    page.click('form[data-action="quiz-submit"] button:not([type="button"])')
    page.locator(".feedback-box").wait_for()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mastery-demo-") as temp:
        home = Path(temp)
        database = home / "workspace.sqlite"
        server = make_server(home)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch()
                page = browser.new_page(viewport={"width": 1440, "height": 1050})
                errors: list[str] = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

                def visit(name: str, route: str = "") -> None:
                    page.evaluate("(hash) => { location.hash = hash; }", route or name.replace(" ", "%20"))
                    page.locator(f'main[data-page="{name}"]').wait_for()

                def shot(filename: str) -> None:
                    page.locator("aside:empty").wait_for(state="attached", timeout=10000)
                    page.wait_for_timeout(800)
                    page.screenshot(path=str(OUT / filename), animations="disabled")

                page.goto(f"http://127.0.0.1:{server.server_port}", wait_until="networkidle")
                page.get_by_role("button", name="Install lessons").click()
                page.get_by_role("button", name="Install lessons").wait_for(state="detached", timeout=60000)
                add_demo_records(database)
                page.reload(wait_until="networkidle")

                visit("Assessments", "Assessments/M001")
                answer_quiz(page, database, "M001")
                shot("assessment.png")
                visit("Dashboard")
                shot("dashboard.png")

                page.fill("#global-query", "gradient descent")
                page.click("#global-search button")
                page.locator("#catalog a").first.wait_for()
                assert "gradient descent" in page.locator("#catalog").inner_text().lower()

                page.fill("#global-query", "")

                visit("My Learning", "My%20Learning/X042")
                page.fill('form[data-action="note"] textarea', "Demo note: prior times likelihood.")
                page.click('form[data-action="note"] button')
                page.get_by_text("Demo note: prior times likelihood.").wait_for()
                shot("lesson.png")
                assert page.locator("mjx-container").count() > 0, "Maths did not render"

                visit("My Projects")
                shot("projects.png")
                visit("ML Engineering Lab")
                page.get_by_role("heading", name="Model comparison").wait_for()
                shot("model-lab.png")
                for name in ("Curriculum", "Revision Schedule", "Recommendations", "Coding Labs", "Capstones", "Settings and Backups"):
                    visit(name)

                page.set_viewport_size({"width": 390, "height": 844})
                visit("Dashboard")
                overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
                assert overflow <= 0, f"Mobile page is {overflow}px too wide"
                shot("mobile.png")
                assert not errors, errors
                browser.close()
        finally:
            server.shutdown()
            server.server_close()
            server.profile_lock.close()
    print(f"Browser check passed. Screenshots saved to {OUT}")


if __name__ == "__main__":
    main()
