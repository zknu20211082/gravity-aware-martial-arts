"""Download the public data sets used in the study.

    python data_prep/download.py --list
    python data_prep/download.py taijiquan karate judges cmu
    python data_prep/download.py kungfu

Interrupted downloads are resumed. Archives are checked against the MD5 sums published by the
repositories, and GitHub files against their Git object hashes. The archives need about 13.7 GB.
"""

import argparse
import hashlib
import http.client
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from gravattn.paths import DATA

HEADERS = {"User-Agent": "public-data-downloader/1.0"}
CHUNK = 1 << 20
NETWORK_ERRORS = (OSError, http.client.HTTPException)

DATASETS = {
    "taijiquan": "UMONS-TAICHI, optical motion capture and Kinect V2 (3.8 GB)",
    "karate": "Kyokushin karate, optical motion capture of 37 athletes (9.9 GB)",
    "judges": "MTL-AQA, score sheets of diving judges (10 MB)",
    "cmu": "CMU motion capture, subjects 12 and 135 (55 MB)",
    "kungfu": "KungfuAthleteBot, joint angles for pretraining (95 MB)",
}

ZENODO = "https://zenodo.org/record/2784581/files/{}?download=1"
UMONS_FILES = {
    "Segmented_Kinect.zip": "f783bbe1c8c19dbebb9ca3dbc2265f83",
    "Segmented_TSV.zip": "03969cc686f0a750437069c116ff4e21",
    "Labels.zip": "35de96a035c9d3b41619ac1f9932f946",
}
UMONS_METADATA = "https://raw.githubusercontent.com/numediart/UMONS-TAICHI/master/Metadata.txt"

KARATE_FILE = "https://ndownloader.figshare.com/files/24601187"
KARATE_MD5 = "b7f9da78ee9665c401dc0f45d3608e9f"

# Repository, commit and path prefixes
GITHUB = {
    "judges": (
        "ParitoshParmar/MTL-AQA",
        "bf7dcb2e09e7e9d91eafe9ce58ed28f5b31f05d4",
        ("MTL-AQA_dataset_release/",),
    ),
    "cmu": (
        "una-dinosauria/cmu-mocap",
        "09a07f54f3bbb58797325f009282d0b2048a2871",
        ("data/012/", "data/135/"),
    ),
}

KUNGFU_REPOSITORY = "datasets/LuluCao/KungfuAthleteBot"
KUNGFU_REVISION = "ff09f3795dc99bef73b21413b03fa8470917a22c"
KUNGFU_BODY_FILE = "kungfu_athlete_for_g1_29dof/datasets/org_smooth_mj/1007.npz"


def request(url, start=0):
    headers = dict(HEADERS, Range=f"bytes={start}-") if start else HEADERS
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)


def read(url, attempts=6):
    for attempt in range(1, attempts + 1):
        try:
            with request(url) as r:
                return r.read()
        except NETWORK_ERRORS:
            if attempt == attempts:
                raise
            time.sleep(3 * attempt)


def md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url, path, checksum, attempts=20):
    """Download a large file with resumption and verify its MD5 sum."""
    if path.exists():
        if md5(path) == checksum:
            print(f"{path.name}: complete")
            return
        raise SystemExit(f"{path}: MD5 mismatch, delete the file and try again")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(1, attempts + 1):
        start = part.stat().st_size if part.exists() else 0
        try:
            with request(url, start) as r:
                resumed = start > 0 and r.status == 206
                done = start if resumed else 0
                length = r.headers["Content-Length"]  # not sent for all archives
                total = done + int(length) if length else None
                shown = time.time()
                with open(part, "ab" if resumed else "wb") as f:
                    for block in iter(lambda: r.read(CHUNK), b""):
                        f.write(block)
                        done += len(block)
                        if time.time() - shown > 10:
                            shown = time.time()
                            print(f"{path.name}: {done / CHUNK:.0f} MB", flush=True)
            if total is None or done == total:
                break
        except NETWORK_ERRORS as error:
            if getattr(error, "code", None) == 416:  # nothing left to download
                break
            print(f"{path.name}: {error}, attempt {attempt}")
        time.sleep(min(60, 3 * attempt))
    if md5(part) != checksum:
        raise SystemExit(f"{part}: MD5 mismatch, delete the file and try again")
    part.replace(path)
    print(f"{path.name}: complete")


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def git_hash(content):
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def download_github(name):
    repository, commit, prefixes = GITHUB[name]
    tree = json.loads(
        read(f"https://api.github.com/repos/{repository}/git/trees/{commit}?recursive=1")
    )
    files = [t for t in tree["tree"] if t["type"] == "blob" and t["path"].startswith(prefixes)]

    def get(item):
        path = DATA / name / item["path"]
        if path.exists() and git_hash(path.read_bytes()) == item["sha"]:
            return
        url = f"https://raw.githubusercontent.com/{repository}/{commit}/"
        content = read(url + urllib.parse.quote(item["path"]))
        if git_hash(content) != item["sha"]:
            raise OSError(f"hash mismatch: {item['path']}")
        write(path, content)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(get, files))
    print(f"{name}: {len(files)} files")


def download_kungfu():
    """Smoothed joint angles, and one file with body positions to calibrate the kinematic tree."""
    url = f"https://huggingface.co/api/{KUNGFU_REPOSITORY}/revision/{KUNGFU_REVISION}?blobs=true"
    listing = {f["rfilename"]: f["size"] for f in json.loads(read(url))["siblings"]}
    base = f"https://huggingface.co/{KUNGFU_REPOSITORY}/resolve/{KUNGFU_REVISION}/"
    jobs = {KUNGFU_BODY_FILE: DATA / "kungfu" / "body_positions.npz"}
    for name in listing:
        if "/org_smooth/" in name and name.endswith(".npz"):
            subset, _, motion = name.split("/")[-3:]
            jobs[name] = DATA / "kungfu" / "qpos" / f"{subset}__{motion}"

    def get(job):
        name, path = job
        if path.exists() and path.stat().st_size == listing[name]:
            return
        content = read(base + urllib.parse.quote(name))
        if len(content) != listing[name]:
            raise OSError(f"incomplete file: {name}")
        write(path, content)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(get, jobs.items()))
    print(f"kungfu: {len(jobs)} files")


def main():
    parser = argparse.ArgumentParser(description="Download the public data sets.")
    parser.add_argument("datasets", nargs="*", metavar="dataset")
    parser.add_argument("--list", action="store_true", help="show the data sets and exit")
    args = parser.parse_args()
    unknown = set(args.datasets) - set(DATASETS)
    if unknown:
        parser.error(f"unknown data set: {', '.join(sorted(unknown))}")
    if args.list or not args.datasets:
        for name, text in DATASETS.items():
            print(f"{name:10s} {text}")
        return
    for name in args.datasets:
        if name == "taijiquan":
            for file, checksum in UMONS_FILES.items():
                fetch(ZENODO.format(file), DATA / "umons" / file, checksum)
            write(DATA / "umons" / "Metadata.txt", read(UMONS_METADATA))
        elif name == "karate":
            fetch(KARATE_FILE, DATA / "karate" / "Karate.zip", KARATE_MD5)
        elif name == "kungfu":
            download_kungfu()
        else:
            download_github(name)


if __name__ == "__main__":
    main()
