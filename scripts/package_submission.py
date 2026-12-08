"""Build and audit the course submission. Run this in a Git working tree."""

import argparse
import codecs
import html
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

INTERNAL = {"docs/workflow.md", "scripts/workflow.mjs"}
PRIVATE_DIRS = {
    ".git",
    ".github",
    ".agents",
    ".githooks",
    ".codex",
    ".claude",
    ".local",
    ".ssh",
    ".aws",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".vscode",
    ".idea",
    "node_modules",
    "checkpoints",
    "weights",
    "wandb",
    "runs",
}
PRIVATE_FILES = {
    "agents.md",
    "contributing.md",
    ".ds_store",
    "thumbs.db",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "id_rsa",
    "id_ed25519",
    "credentials.json",
}
PRIVATE_SUFFIXES = {
    ".pth",
    ".pt",
    ".ckpt",
    ".safetensors",
    ".onnx",
    ".bin",
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".db",
    ".sqlite",
    ".pyc",
    ".zip",
    ".tar",
    ".gz",
    ".flac",
}
CJK = re.compile(
    r"[\u1100-\u11ff\u2e80-\u312f\u3130-\u318f\u3190-\u33ff\u3400-\u4dbf"
    r"\u4e00-\u9fff\ua960-\ua97f\uac00-\ud7ff\uf900-\ufaff\ufe30-\ufe4f"
    r"\uff01-\uff9f\uffa0-\uffdc\U00016fe0-\U00016fff\U0001aff0-\U0001b16f"
    r"\U0001f200-\U0001f2ff\U00020000-\U0002fa1f\U00030000-\U0003347f]"
)


def excluded(path):
    path = PurePosixPath(str(path).lower())
    return (
        str(path) in INTERNAL
        or path.name in PRIVATE_FILES
        or any(
            part in PRIVATE_DIRS
            or part == ".env"
            or part.startswith(".env.")
            or part.endswith(".egg-info")
            for part in path.parts
        )
        or path.suffix in PRIVATE_SUFFIXES
        or path.parts[0] in {"datasets", "data", "dist", "build"}
        or path.is_relative_to("experiments/outputs/raw")
        or path.is_relative_to("web/dist")
    )


def check_text(text, name):
    match = CJK.search(text)
    if match:
        line = text.count("\n", 0, match.start()) + 1
        raise ValueError(f"{name}, line {line}: CJK character U+{ord(match[0]):04X}")


def pdf_text(data, name):
    # Audit the bytes in the ZIP, not a potentially different source document.
    try:
        from pypdf import PdfReader
    except ImportError:
        converter = shutil.which("pdftotext")
        if converter is None:
            raise ValueError(
                f"{name}: install the [packaging] extra or pdftotext to audit PDF text"
            ) from None
        # Git Bash ships Xpdf, which requires files instead of stdin/stdout.
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "document.pdf"
            output = source.with_suffix(".txt")
            source.write_bytes(data)
            result = subprocess.run(
                [converter, "-enc", "UTF-8", source, output], capture_output=True
            )
            if result.returncode or not output.is_file():
                raise ValueError(f"{name}: pdftotext could not read this PDF")
            text = output.read_text(encoding="utf-8-sig")
    else:
        try:
            text = "\n".join(
                page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages
            )
        except Exception as exc:
            raise ValueError(f"{name}: could not extract PDF text: {exc}") from exc
    if not text.strip():
        raise ValueError(f"{name}: PDF has no extractable text to audit")
    return text


def audit(name, data):
    check_text(name, "Archive path " + name)
    suffix = PurePosixPath(name).suffix.lower()
    if suffix == ".pdf":
        check_text(pdf_text(data, name), name)
        return
    if suffix in {".pptx", ".docx", ".xlsx"}:
        with zipfile.ZipFile(io.BytesIO(data)) as document:
            for member in document.infolist():
                if not member.is_dir():
                    audit(f"{name}!/{member.filename}", document.read(member))
        return
    # These media formats carry the audio samples and rasterized figures. A text file
    # with a media extension must still pass the text audit.
    if (
        (suffix == ".png" and data.startswith(b"\x89PNG\r\n\x1a\n"))
        or (suffix in {".jpg", ".jpeg"} and data.startswith(b"\xff\xd8\xff"))
        or (suffix == ".wav" and data[:4] == b"RIFF" and data[8:12] == b"WAVE")
        or (
            suffix == ".mp3"
            and (data.startswith(b"ID3") or data[:2] in {b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"})
        )
    ):
        return
    encoding = "utf-8-sig"
    if data.startswith((codecs.BOM_UTF32_BE, codecs.BOM_UTF32_LE)):
        encoding = "utf-32"
    elif data.startswith((codecs.BOM_UTF16_BE, codecs.BOM_UTF16_LE)):
        encoding = "utf-16"
    try:
        content = data.decode(encoding)
    except UnicodeDecodeError as exc:
        raise ValueError(f"{name}: unrecognized binary or unsupported text encoding") from exc
    if "\0" in content:
        raise ValueError(f"{name}: unrecognized binary or unsupported text encoding")
    check_text(content, name)
    if suffix in {".xml", ".rels", ".html", ".htm", ".svg"}:
        check_text(html.unescape(content), name)
    elif suffix == ".json":
        try:
            decoded = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{name}: invalid JSON: {exc}") from exc
        check_text(json.dumps(decoded, ensure_ascii=False), name)


def tracked_files(root):
    listing = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=root)
    for entry in listing.split(b"\0"):
        if not entry:
            continue
        metadata, raw_name = entry.split(b"\t", 1)
        mode, _, stage = metadata.split()
        name = raw_name.decode("utf-8")
        if excluded(name):
            continue
        if stage != b"0" or mode not in {b"100644", b"100755"}:
            raise ValueError(f"{name}: resolve conflicts, links or submodules before packaging")
        path = root / name
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"{name}: expected a regular working-tree file")
        yield name, path, int(mode, 8)


def build(student_id, student_name, output_dir):
    root = Path(
        subprocess.check_output(["git", "rev-parse", "--show-toplevel"], encoding="utf-8").strip()
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{student_id}_{student_name}_project.zip"
    with tempfile.NamedTemporaryFile(dir=output_dir, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with zipfile.ZipFile(temporary, "w") as archive:
            for name, path, mode in tracked_files(root):
                member = zipfile.ZipInfo(name)
                member.create_system = 3
                member.external_attr = mode << 16
                archive.writestr(member, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(temporary) as archive:
            if not archive.namelist():
                raise ValueError("No tracked course files found")
            for member in archive.infolist():
                audit(member.filename, archive.read(member))
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target.resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student_id", metavar="ID")
    parser.add_argument("student_name", metavar="Name")
    parser.add_argument("output_dir", nargs="?", default=Path("."), type=Path)
    args = parser.parse_args()
    for field in (args.student_id, args.student_name):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", field):
            parser.error(
                "ID and Name must begin with an ASCII letter or digit and contain only letters, digits, '-' or '_'."
            )
    try:
        print(f"Audited submission: {build(args.student_id, args.student_name, args.output_dir)}")
    except (OSError, ValueError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        sys.exit(f"Packaging failed: {exc}")


if __name__ == "__main__":
    main()
