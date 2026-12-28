"""Skrivning av filer i data/."""
import os
import tempfile
from pathlib import Path


def write_text(path: Path, text: str, mode: int = 0o644):
    """Skriver hela filen eller inget: temporär fil i samma katalog som sedan byter namn. Ett avbrott
    mitt i skrivningen lämnar den gamla filen orörd. mode gäller nya filer; befintliga behåller sin."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, path.stat().st_mode & 0o777 if path.exists() else mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
