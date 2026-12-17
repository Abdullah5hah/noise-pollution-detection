"""Download, verify and extract UrbanSound8K (about 6 GB).

Run with: python scripts/download_dataset.py
If interrupted, run it again: the download continues where it stopped.
"""

import hashlib
import shutil
import sys
import tarfile
import time
from pathlib import Path

import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from noise_ai import config  # noqa: E402

CHUNK_BYTES = 1024 * 1024
TIMEOUT_SECONDS = 60
MAX_FAILURES_IN_A_ROW = 5
RETRY_DELAY_SECONDS = 5


class DownloadError(RuntimeError):
    """The archive could not be downloaded or verified."""


def _progress(total: int | None, description: str, initial: int = 0) -> tqdm:
    return tqdm(
        total=total,
        initial=initial,
        desc=description,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
    )


def _fetch_rest(url: str, part_path: Path) -> None:
    """Append the bytes missing from part_path, raising if the stream is cut."""
    have = part_path.stat().st_size if part_path.exists() else 0
    # "identity" stops the server compressing, which would break byte offsets.
    headers = {"Accept-Encoding": "identity"}
    if have:
        headers["Range"] = f"bytes={have}-"
    with requests.get(
        url, headers=headers, stream=True, timeout=TIMEOUT_SECONDS
    ) as response:
        if response.status_code == 416:  # nothing left to send
            total = response.headers.get("Content-Range", "").rpartition("/")[2]
            if total in ("", "*", str(have)):  # the MD5 check settles any doubt
                return
            part_path.unlink()
            raise requests.ConnectionError("partial file was invalid, restarting")
        response.raise_for_status()
        if response.status_code != 206:  # server ignored Range: start over
            have = 0
        length = response.headers.get("Content-Length")
        total = have + int(length) if length else None
        with (
            open(part_path, "ab" if have else "wb") as file,
            _progress(total, "Downloading", have) as bar,
        ):
            for chunk in response.iter_content(CHUNK_BYTES):
                file.write(chunk)
                bar.update(len(chunk))
    if total is not None and part_path.stat().st_size != total:
        raise requests.ConnectionError("connection closed early")


def download(url: str, archive_path: Path) -> None:
    """Download to archive_path, resuming and retrying dropped connections."""
    part_path = archive_path.with_name(archive_path.name + ".part")
    part_path.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    while True:
        size_before = part_path.stat().st_size if part_path.exists() else 0
        try:
            _fetch_rest(url, part_path)
            break
        except requests.RequestException as error:
            status = getattr(error.response, "status_code", None)
            if status is not None and 400 <= status < 500 and status != 429:
                raise DownloadError(f"server refused the download: {error}") from error
            size_now = part_path.stat().st_size if part_path.exists() else 0
            failures = 1 if size_now > size_before else failures + 1
            if failures >= MAX_FAILURES_IN_A_ROW:
                raise DownloadError(
                    f"giving up after {failures} failed attempts: {error}\n"
                    "Run the script again to resume."
                ) from error
            print(f"\n{error}\nRetrying in {RETRY_DELAY_SECONDS} s...")
            time.sleep(RETRY_DELAY_SECONDS)
    part_path.replace(archive_path)


def verify_md5(path: Path, expected: str) -> None:
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as file, _progress(path.stat().st_size, "Verifying") as bar:
        while chunk := file.read(CHUNK_BYTES):
            digest.update(chunk)
            bar.update(len(chunk))
    if digest.hexdigest() != expected:
        raise DownloadError(
            f"MD5 mismatch: expected {expected}, got {digest.hexdigest()}.\n"
            f"The file is corrupt. Delete {path} and run the script again."
        )


def extract(archive_path: Path, dataset_dir: Path) -> None:
    """Extract via a temporary folder, so dataset_dir only exists when complete."""
    temporary = dataset_dir.with_name(dataset_dir.name + ".extracting")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in tqdm(archive, desc="Extracting", unit="file"):
            archive.extract(member, temporary, filter="data")
    (temporary / "UrbanSound8K").replace(dataset_dir)
    shutil.rmtree(temporary)


def fetch_dataset(
    url: str = config.DATASET_URL,
    md5: str = config.DATASET_MD5,
    dataset_dir: Path = config.DATASET_DIR,
) -> None:
    if dataset_dir.exists():
        print(f"{dataset_dir} already exists, nothing to do.")
        return
    archive_path = dataset_dir.parent / "UrbanSound8K.tar.gz"
    if not archive_path.exists():
        download(url, archive_path)
    verify_md5(archive_path, md5)
    extract(archive_path, dataset_dir)
    print(f"Dataset ready in {dataset_dir}")
    print(f"You may delete {archive_path} to free disk space.")


def main() -> int:
    try:
        fetch_dataset()
    except DownloadError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Run the script again to resume.", file=sys.stderr)
        return 130
    n_clips = sum(1 for _ in config.DATASET_DIR.glob("audio/fold*/*.wav"))
    print(f"Found {n_clips} clips (expected {config.DATASET_CLIP_COUNT}).")
    return 0 if n_clips == config.DATASET_CLIP_COUNT else 1


if __name__ == "__main__":
    sys.exit(main())
