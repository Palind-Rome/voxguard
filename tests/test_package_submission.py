"""Exercise the submission archive from an isolated Git index and working tree."""

import importlib.util
import io
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

HELPER = Path(__file__).resolve().parents[1] / "scripts/package_submission.py"
GIT = shutil.which("git")


@pytest.fixture
def checkout(tmp_path):
    if not GIT:
        pytest.skip("The packaging tool requires Git.")
    subprocess.run([GIT, "init", "-q", "--template=", tmp_path], check=True)
    return tmp_path


def stage(root, name, data):
    file = root / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(data)
    subprocess.run([GIT, "-C", root, "add", "-f", "--", name], check=True)


def package(root):
    return subprocess.run(
        [sys.executable, "-X", "utf8", HELPER, "0007", "Jane_Doe", "out"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_only_current_tracked_course_files_are_published(checkout):
    stage(checkout, "README.md", b"Before revision")
    (checkout / "README.md").write_bytes(b"Final revision")
    (checkout / "scratch.md").write_text("Untracked")
    stage(checkout, "src/app.py", b"import re\nids = re.compile(r'[\\u4e00-\\u9fff]')")
    for path in [
        "docs/workflow.md",
        "scripts/workflow.mjs",
        ".env.local",
        ".local/log",
        "checkpoints/main/best.pth",
        "data/raw/file.wav",
        ".github/workflows/ci.yml",
    ]:
        stage(checkout, path, b"Internal")
    result = package(checkout)
    assert result.returncode == 0, result.stderr
    with zipfile.ZipFile(checkout / "out/0007_Jane_Doe_project.zip") as archive:
        assert set(archive.namelist()) == {"README.md", "src/app.py"}
        assert archive.read("README.md") == b"Final revision"


@pytest.mark.parametrize("kind", ["filename", "python", "utf16", "json", "slides", "unknown"])
def test_audit_failure_keeps_existing_archive(checkout, kind):
    symbol = chr(0x6F22)
    name, data = {
        "filename": (f"web/{symbol}.js", b"text"),
        "python": ("app.py", ("# " + symbol).encode()),
        "utf16": ("nested/deeper/sample.txt", symbol.encode("utf-16")),
        "unknown": ("encoded.dat", b"\x00\xff\x11"),
        "json": ("web/ui.json", b'{"label":"\\u6f22"}'),
    }.get(kind, ("docs/slides/demo.pptx", b""))
    if kind == "slides":
        content = io.BytesIO()
        with zipfile.ZipFile(content, "w") as slide:
            slide.writestr("ppt/notesSlides/notesSlide1.xml", "<note>&#28450;</note>")
        data = content.getvalue()
    stage(checkout, name, data)
    out = checkout / "out/0007_Jane_Doe_project.zip"
    out.parent.mkdir()
    out.write_bytes(b"Previous successful build")
    result = package(checkout)
    assert result.returncode != 0 and name in result.stderr
    assert out.read_bytes() == b"Previous successful build"


def test_gitlink_cannot_silently_disappear(checkout):
    subprocess.run(
        [
            GIT,
            "-C",
            checkout,
            "update-index",
            "--add",
            "--cacheinfo",
            "160000," + "a" * 40 + ",subproject",
        ],
        check=True,
    )
    result = package(checkout)
    assert result.returncode != 0 and "subproject" in result.stderr


def test_final_report_is_audited_from_archive_bytes(checkout):
    if importlib.util.find_spec("pypdf") is None and not shutil.which("pdftotext"):
        pytest.skip("PDF audit requires the packaging extra or pdftotext.")
    name = "docs/report/VoxGuard_Final_Report.pdf"
    pdf = (HELPER.parents[1] / name).read_bytes()
    stage(checkout, name, pdf)
    assert package(checkout).returncode == 0
    with zipfile.ZipFile(checkout / "out/0007_Jane_Doe_project.zip") as archive:
        assert archive.read(name) == pdf
    (checkout / name).write_bytes(b"Invalid PDF")
    result = package(checkout)
    assert result.returncode != 0 and name in result.stderr
