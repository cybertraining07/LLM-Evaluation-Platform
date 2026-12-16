import hashlib
from pathlib import Path


def calculate_sha256(path: str | Path) -> str:
    """Calculate a file's SHA-256 hash without loading it all into memory."""

    file_path = Path(path)

    if not file_path.is_file():
        raise FileNotFoundError(f"File does not exist: {file_path}")

    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()
