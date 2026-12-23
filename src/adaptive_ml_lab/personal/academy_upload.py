"""Bounded, non-executing import of cumulative Academy ZIP packages."""
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
import csv
import json
import stat
import tempfile
import zipfile

from .academy_service import import_academy_directory
from .store import require

MAX_FILES = 2500
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_EXPANDED_BYTES = 64 * 1024 * 1024


@contextmanager
def unpack_academy(stream):
    """Only accept a flat Academy or a single academy/ wrapper; never extractall."""
    with tempfile.TemporaryDirectory(prefix='academy-upload-') as tmp:
        root = Path(tmp)
        try:
            with zipfile.ZipFile(stream) as archive:
                infos = archive.infolist()
                require(0 < len(infos) <= MAX_FILES, 'Invalid Academy ZIP member count')
                seen = set()
                total = 0
                for info in infos:
                    name = info.filename
                    path = PurePosixPath(name)
                    require(name and '\\' not in name and not path.is_absolute()
                            and '..' not in path.parts and ':' not in name
                            and all(part not in ('', '.') for part in name.rstrip('/').split('/')),
                            'Unsafe Academy ZIP path')
                    require(not info.flag_bits & 1, 'Encrypted Academy ZIP is unsupported')
                    kind = stat.S_IFMT(info.external_attr >> 16)
                    require(kind in (0, stat.S_IFREG, stat.S_IFDIR), 'Unsafe Academy ZIP entry type')
                    require(path.as_posix().casefold() not in seen, 'Duplicate Academy ZIP path')
                    seen.add(path.as_posix().casefold())
                    if info.is_dir():
                        (root / path).mkdir(parents=True, exist_ok=True)
                        continue
                    total += info.file_size
                    require(info.file_size <= MAX_FILE_BYTES and total <= MAX_EXPANDED_BYTES,
                            'Academy ZIP expanded size exceeds limit')
                    target = root / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(info) as src, target.open('xb') as dst:
                        remaining = info.file_size
                        while chunk := src.read(65536):
                            remaining -= len(chunk)
                            require(remaining >= 0, 'Invalid Academy ZIP entry size')
                            dst.write(chunk)
                        require(remaining == 0, 'Invalid Academy ZIP entry size')
            if (root / 'manifest.json').is_file():
                base = root
            else:
                children = list(root.iterdir())
                require(len(children) == 1 and children[0].is_dir()
                        and (children[0] / 'manifest.json').is_file(),
                        'Expected a standalone cumulative Academy ZIP with manifest.json')
                base = children[0]
        except (zipfile.BadZipFile, NotImplementedError, RuntimeError) as exc:
            raise ValueError('Invalid or unsupported Academy ZIP') from exc
        yield base


def _ids(c, package, version):
    if version is None:
        return set()
    result = set()
    for table, column, extra in (
        ('resource', 'id', " AND kind='lesson'"),
        ('academy_question', 'question_id', ''),
        ('academy_lab', 'lab_id', ''),
        ('academy_capstone', 'capstone_id', ''),
    ):
        result.update((table, row[0]) for row in c.execute(
            f'SELECT {column} FROM {table} WHERE package=? AND version=?' + extra,
            (package, version)))
    return result


def upload_academy(c, stream, package, version, preview=False):
    """Preview via rollback; install atomically; refuse cumulative coverage loss."""
    with unpack_academy(stream) as base:
        c.execute('BEGIN IMMEDIATE')
        try:
            catalog = list(csv.DictReader((base / 'catalog/topics_400.csv').read_text(encoding='utf-8').splitlines()))
            expected = {(r[0], r[1], r[2], r[3]) for r in c.execute('SELECT id,title,track,position FROM topic')}
            observed = {(r['topic_id'], r['topic_name'], r['track'], int(r['relative_order'])) for r in catalog}
            require(len(catalog) == len(expected) and observed == expected, 'Academy catalog does not match the application curriculum')
            previous = c.execute('SELECT max(version) FROM academy WHERE package=?',
                                 (package,)).fetchone()[0]
            old_ids = _ids(c, package, previous)
            result = import_academy_directory(c, base, package, version)
            counts = json.loads((base / 'manifest.json').read_text(encoding='utf-8'))['completed_deliverables']
            for name, key in (('lessons', 'completed_lesson_count'), ('questions', 'completed_question_count'), ('labs', 'completed_laboratory_count'), ('capstones', 'completed_capstone_count')):
                require(type(counts[key]) is int and counts[key] == result[name], 'Academy manifest inventory mismatch: ' + name)
            require(result['lessons'] > 0, 'Academy contains no lessons')
            new_ids = _ids(c, package, version)
            require(not (old_ids - new_ids), 'Cumulative update would remove existing Academy resources')
            result['previous_version'] = previous
            result['preview'] = preview
            if preview:
                c.rollback()
            else:
                c.commit()
            return result
        except BaseException:
            c.rollback()
            raise
