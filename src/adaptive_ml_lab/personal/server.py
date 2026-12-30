"""Single-owner, loopback-only local application and experiment worker."""

import argparse
import fcntl
import json
import os
import secrets
import sqlite3
import subprocess
import sys
import threading
import webbrowser
from contextlib import closing
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException
from werkzeug.serving import make_server as serve

from .academy_service import build_lab_download_zip, get_topic_quiz, list_capstones, list_labs
from .insights import progress_csv, study_insights
from .academy_upload import upload_academy
from .store import DEFAULT_PACKAGE, ROOT, command, connect, initialize, require
from .workspace import (
    export,
    import_data,
    materials,
    recommendations,
    snapshot,
    state,
    read_snapshot,
)

STATIC = Path(__file__).with_name("static")


def make_server(home, port=0):
    home.mkdir(parents=True, mode=0o700, exist_ok=True)
    lock = (home / "app.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        raise ValueError("This profile is already open")
    path = home / "workspace.sqlite"
    initialize(path)
    with closing(connect(path)) as c, c:
        c.execute("UPDATE run SET status='interrupted' WHERE status='running'")
    token = secrets.token_urlsafe(32)
    mutex = threading.RLock()
    children = {}
    app = Flask(__name__, static_folder=None, template_folder=str(STATIC))
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

    def finish(ident, child):
        out, err = child.communicate()
        try:
            result = (
                json.loads(out) if child.returncode == 0 else {"error": err[-2000:]}
            )
            status = "finished" if child.returncode == 0 else "failed"
        except ValueError:
            status, result = "failed", {"error": "Invalid experiment output"}
        with mutex, closing(connect(path)) as c, c:
            c.execute(
                "UPDATE run SET status=?,result=? WHERE id=? AND status='running'",
                (status, json.dumps(result), ident),
            )
            children.pop(ident, None)

    @app.before_request
    def local_only():
        if request.host != f"127.0.0.1:{server.server_port}":
            return jsonify(error="Invalid host"), 403
        if request.method == "POST" and (
            request.headers.get("Origin") != "http://" + request.host
            or not secrets.compare_digest(
                request.headers.get("X-CSRF-Token", ""), token
            )
        ):
            return jsonify(error="Invalid request origin or token"), 403

    @app.after_request
    def headers(response):
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; style-src-elem 'self' 'unsafe-inline'; style-src-attr 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'none'",
            }
        )
        return response

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/<name>")
    def asset(name):
        require(name in ("app.js", "app.css", "lesson_renderer.js", "mathjax-config.js", "dashboard-art.png", "workspace-art.png", "landing.html", "landing.css", "landing.js"), "Unknown asset")
        return send_from_directory(STATIC, name)

    @app.get("/landing-fonts/<name>")
    def landing_font(name):
        return send_from_directory(STATIC / "landing-fonts", name)

    @app.get("/vendor/tex-svg.js")
    def mathjax_bundle():
        return send_from_directory(STATIC / "vendor", "tex-svg.js")

    @app.get("/api/<action>")
    def read(action):
        with mutex, closing(connect(path)) as c:
            if action == "state":
                result = state(c)
                result.update(
                    token=token,
                    home=str(home),
                    backups=sorted(p.name for p in home.glob("backup-*.sqlite")),
                )
            elif action == "export":
                result = export(c)
            elif action == "insights":
                result = study_insights(c, int(request.args.get("days", "30")))
            elif action == "progress-csv":
                return Response(
                    "\ufeff" + progress_csv(c),
                    mimetype="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="adaptive-learning-progress.csv"'},
                )
            elif action == "materials":
                result = materials(c, request.args["topic"])
            elif action == "recommend":
                result = recommendations(c, int(request.args.get("budget", "60")))
            elif action == "quiz":
                result = get_topic_quiz(c, request.args["topic"])
            elif action == "labs":
                result = list_labs(c)
            elif action == "capstones":
                result = list_capstones(c)
            elif action == "lab-download":
                fname, payload = build_lab_download_zip(
                    c,
                    request.args["package"],
                    int(request.args["version"]),
                    request.args["lab_id"],
                )
                return Response(
                    payload,
                    mimetype="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"'},
                )
            elif action == "run":
                ident = request.args["id"]
                if ident == "reference":
                    result = json.loads(
                        (ROOT / "outputs/reports/benchmark.json").read_text()
                    )
                else:
                    row = c.execute(
                        "SELECT result FROM run WHERE id=?", (ident,)
                    ).fetchone()
                    require(row, "Unknown run")
                    result = json.loads(row[0])
            else:
                return jsonify(error="Unknown route"), 404
        return jsonify(result)

    @app.post("/api/academy-zip")
    def academy_zip():
        archive = request.files.get("file")
        require(archive is not None and archive.filename, "Choose an Academy ZIP")
        mode = request.form.get("mode", "preview")
        require(mode in ("preview", "install"), "Invalid Academy upload mode")
        with mutex, closing(connect(path)) as c:
            return jsonify(upload_academy(c, archive.stream,
                request.form.get("package", DEFAULT_PACKAGE),
                int(request.form.get("version", "0")), preview=mode == "preview"))

    @app.post("/api/<action>")
    def write(action):
        d = request.get_json()
        require(isinstance(d, dict), "Expected JSON object")
        with mutex, closing(connect(path)) as c:
            if action == "backup":
                result = snapshot(c, path).name
            elif action in ("import", "restore", "preview"):
                require(not children, "Wait until active experiments finish")
                if action == "restore":
                    name = d["name"]
                    require(
                        name in [p.name for p in home.glob("backup-*.sqlite")],
                        "Unknown backup",
                    )
                    bundle = read_snapshot(home / name)
                else:
                    bundle = d["bundle"]
                if action == "preview":
                    with closing(sqlite3.connect(":memory:")) as staged:
                        staged.row_factory = sqlite3.Row
                        c.backup(staged)
                        staged.execute("PRAGMA foreign_keys=ON")
                        import_data(staged, bundle)
                    result = {t: len(v) for t, v in bundle["tables"].items()}
                else:
                    snapshot(c, path)
                    import_data(c, bundle, replace=action == "restore")
                    result = True
            else:
                key = request.headers.get("Idempotency-Key")
                if (
                    action == "lab"
                    and children
                    and not c.execute(
                        "SELECT 1 FROM receipt WHERE id=?", (key,)
                    ).fetchone()
                ):
                    raise ValueError("An experiment is already running")
                result = command(c, action, d, key)
                if (
                    action == "lab"
                    and result not in children
                    and c.execute(
                        "SELECT status FROM run WHERE id=?", (result,)
                    ).fetchone()[0]
                    == "running"
                ):
                    try:
                        child = subprocess.Popen(
                            [
                                sys.executable,
                                "-m",
                                "adaptive_ml_lab.personal.experiment",
                                "--recipe",
                                d.get("recipe", "benchmark"),
                                "--regularization",
                                str(d.get("regularization", 2)),
                            ],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                            env={
                                **os.environ,
                                "OPENBLAS_NUM_THREADS": "1",
                                "OMP_NUM_THREADS": "1",
                                "MKL_NUM_THREADS": "1",
                            },
                        )
                    except OSError:
                        with c:
                            c.execute(
                                "UPDATE run SET status='failed' WHERE id=?", (result,)
                            )
                        raise
                    children[result] = child
                    threading.Thread(
                        target=finish, args=(result, child), daemon=True
                    ).start()
        return jsonify(result)

    def invalid(e):
        return jsonify(error=str(e)), e.code if isinstance(e, HTTPException) else 400

    for exc in (
        HTTPException,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        sqlite3.Error,
        OSError,
    ):
        app.register_error_handler(exc, invalid)
    server = serve("127.0.0.1", port, app, threaded=True)
    server.profile_lock = lock
    return server


def default_home():
    """Per-user data folder: Application Support on macOS, XDG data dir elsewhere."""
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/Adaptive ML Lab"
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share"
    return Path(base) / "adaptive-ml-lab"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--home",
        type=Path,
        default=default_home(),
    )
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    server = make_server(args.home, args.port)
    url = f"http://127.0.0.1:{server.server_port}"
    print(url, flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.profile_lock.close()


if __name__ == "__main__":
    main()
