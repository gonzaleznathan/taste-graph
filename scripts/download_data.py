"""Download MovieLens latest-small from GroupLens and check it. Run: python scripts/download_data.py"""

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, data

FILES = ("movies.csv", "ratings.csv", "tags.csv", "README.txt")


def main() -> None:
    settings = config.load()["data"]
    folder = config.ROOT / settings["dir"]
    if all((folder / name).exists() for name in FILES):
        print(f"Already downloaded: {folder}")
    else:
        print(f"Downloading {settings['url']} (about 1 MB)")
        with urllib.request.urlopen(settings["url"], timeout=60) as reply:
            content = reply.read()
        found = hashlib.md5(content).hexdigest()
        if found != settings["md5"]:
            sys.exit(f"Checksum mismatch: expected {settings['md5']}, got {found}. Nothing was saved.")
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            for name in FILES:
                (folder / name).write_bytes(archive.read(f"ml-latest-small/{name}"))
    for key, value in data.load(folder, settings["positive_threshold"]).checks.items():
        print(f"  {key}: {value}")
    print("Usage terms: see README.txt in that folder. Non-commercial use, with citation.")


if __name__ == "__main__":
    main()
