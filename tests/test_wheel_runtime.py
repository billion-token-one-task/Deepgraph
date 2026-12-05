"""Exercise the built distribution outside the source checkout."""

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def installed_wheel(tmp_path_factory):
    pytest.importorskip("setuptools")
    pytest.importorskip("wheel")
    root = tmp_path_factory.mktemp("wheel-runtime")
    source = root / "source"
    source.mkdir()
    for directory in ROOT.iterdir():
        if directory.is_dir() and (directory / "__init__.py").is_file():
            shutil.copytree(directory, source / directory.name,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("pyproject.toml", "README.md", "LICENSE", "config.py", "main.py"):
        shutil.copy2(ROOT / name, source / name)
    distribution = root / "dist"
    distribution.mkdir()
    result = subprocess.run(
        [sys.executable, "-c", "from setuptools.build_meta import build_wheel; "
         "import sys; build_wheel(sys.argv[1])", str(distribution)],
        cwd=source, text=True, capture_output=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    installed = root / "installed"
    with zipfile.ZipFile(next(distribution.glob("*.whl"))) as archive:
        archive.extractall(installed)
    return installed


def test_wheel_includes_runtime_packages_schemas_and_web_assets(installed_wheel):
    required = []
    for package in ("contracts", "meta_harness"):
        required.extend((ROOT / package).rglob("*.py"))
    required.extend((ROOT / "db").rglob("*.sql"))
    for directory in (ROOT / "web" / "templates", ROOT / "web" / "static"):
        required.extend(path for path in directory.rglob("*") if path.is_file())
    missing = [str(path.relative_to(ROOT)) for path in required
               if not (installed_wheel / path.relative_to(ROOT)).is_file()]
    assert missing == []


def test_wheel_imports_and_initializes_sqlite_without_the_checkout(installed_wheel):
    import flask

    environment = dict(os.environ)
    environment["DEEPGRAPH_DATABASE_URL"] = ""
    environment["DEEPGRAPH_DB_PATH"] = str(installed_wheel.parent / "fresh.db")
    environment["DEEPGRAPH_CONFIG_TOML"] = str(installed_wheel.parent / "absent.toml")
    result = subprocess.run(
        [sys.executable, "-I", "-c", """
import sys
from pathlib import Path
sys.path[:0] = sys.argv[1:]
import main
import contracts.agenda
import meta_harness.runner_contract
from db.database import get_conn
assert Path(main.__file__).resolve().is_relative_to(Path(sys.argv[1]))
main.init_db()
tables = {row[0] for row in get_conn().execute("SELECT name FROM sqlite_master WHERE type='table'")}
assert {'papers', 'deep_insights', 'research_problems'} <= tables
""", str(installed_wheel), str(Path(flask.__file__).resolve().parents[1])],
        cwd=installed_wheel.parent, env=environment, text=True,
        capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
