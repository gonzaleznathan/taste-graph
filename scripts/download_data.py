"""Download MovieLens 32M from GroupLens (239 MB), check it and pack it. Run: python scripts/download_data.py

--zip PATH uses a copy you already have.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, data


def md5(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "md5").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", type=Path, help="path to an ml-32m.zip you already downloaded")
    args = parser.parse_args()
    settings = config.load()["data"]
    folder = config.ROOT / settings["dir"]
    if (folder / "source.md5").exists() and (folder / "source.md5").read_text() == settings["md5"]:
        print(f"Already prepared: {folder}")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        archive = args.zip or folder / "download.zip"
        if not args.zip:
            print(f"Downloading {settings['url']} (239 MB)")
            urllib.request.urlretrieve(settings["url"], archive)
        found = md5(archive)
        if found != settings["md5"]:
            sys.exit(f"Checksum mismatch: expected {settings['md5']}, got {found}. The file was not used.")
        data.pack(archive, settings["archive"], folder, found)
        if not args.zip:
            archive.unlink()
    for key, value in data.load(folder, settings["positive_threshold"]).checks.items():
        print(f"  {key}: {value}")
    print("Usage terms: see README.txt in that folder. Non-commercial use, with citation.")


if __name__ == "__main__":
    main()
