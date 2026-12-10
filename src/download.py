from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
import hashlib
import shutil
import time

from prepare import ARCHIVES

BASE = "https://www.robots.ox.ac.uk/~vgg/data/"
SOURCES = {
    "pet": BASE + "pets/data/",
    "flowers": BASE + "flowers/102/",
}

def download(item):
    dataset, name, digest = item
    path = Path("data") / dataset / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("rb") as file:
            if hashlib.file_digest(file, "md5").hexdigest() == digest:
                return
    partial = path.with_suffix(path.suffix + ".retry")
    sources = [SOURCES[dataset] + name]
    if dataset == "pet":
        sources.append("https://thor.robots.ox.ac.uk/pets/" + name)
    for attempt in range(4):
        for url in sources:
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                with urlopen(Request(url, headers=headers), timeout=20) as response:
                    if response.status == 206 and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise OSError("Unexpected download range")
                    with partial.open("ab" if response.status == 206 else "wb") as file:
                        shutil.copyfileobj(response, file, 1024 * 1024)
                with partial.open("rb") as file:
                    found = hashlib.file_digest(file, "md5").hexdigest()
                if found != digest:
                    raise OSError(f"Checksum mismatch at {partial.stat().st_size} bytes")
                partial.replace(path)
                print(f"Verified {path}", flush=True)
                return
            except OSError as error:
                print(f"{name}, attempt {attempt + 1}: {error}", flush=True)
        time.sleep(2)
    raise RuntimeError(f"Could not download {name}")

if __name__ == "__main__":
    tasks = [(dataset, name, digest) for dataset, entries in ARCHIVES.items() for name, digest in entries.items()]
    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(download, tasks))

