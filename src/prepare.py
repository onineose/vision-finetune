"""Verify and unpack the two Oxford datasets into torchvision's layout."""
import argparse
import hashlib
import shutil
import tarfile
from pathlib import Path

ARCHIVES = {
    "pet": {
        "images.tar.gz": "5c4f3ee8e5d25df40f4fd59a7f44e54c",
        "annotations.tar.gz": "95a8c909bbe2e81eed6a22bccdf3f68f",
    },
    "flowers": {
        "102flowers.tgz": "52808999861908f626f3c1f4e79d11fa",
        "imagelabels.mat": "e0620be6f572b9609742df49c70aed4d",
        "setid.mat": "a5357ecc9cb78c4bef273ce3793fc85c",
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=ARCHIVES)
    args = parser.parse_args()
    source = Path("data") / args.dataset
    target = source / {"pet": "oxford-iiit-pet", "flowers": "flowers-102"}[args.dataset]
    for name, expected in ARCHIVES[args.dataset].items():
        path = source / name
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "md5").hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {path}: {actual}")
    target.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVES[args.dataset]:
        path = source / name
        if name.endswith(".mat"):
            shutil.copyfile(path, target / name)
        else:
            with tarfile.open(path) as archive:
                archive.extractall(target, filter="data")
    print(f"Verified and unpacked {args.dataset}: {target}", flush=True)


if __name__ == "__main__":
    main()
