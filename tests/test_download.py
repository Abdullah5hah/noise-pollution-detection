"""The downloader against a local server and a tiny archive, not the real 6 GB."""

import hashlib
import re
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts import download_dataset
from scripts.download_dataset import DownloadError, fetch_dataset


@pytest.fixture
def archive_bytes(synthetic_dataset, tmp_path):
    path = tmp_path / "source.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        archive.add(synthetic_dataset / "metadata", "UrbanSound8K/metadata")
        archive.add(synthetic_dataset / "audio" / "fold1", "UrbanSound8K/audio/fold1")
    return path.read_bytes()


@pytest.fixture
def server(archive_bytes, monkeypatch):
    """Serves the archive with Range support and records each Range header.

    Set server.cut_first to drop the first connection after that many bytes.
    """
    monkeypatch.setattr(download_dataset, "RETRY_DELAY_SECONDS", 0)
    monkeypatch.setattr(download_dataset, "CHUNK_BYTES", 4096)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requested = self.headers.get("Range")
            httpd.ranges.append(requested)
            start = int(re.match(r"bytes=(\d+)-", requested)[1]) if requested else 0
            total = len(archive_bytes)
            if start >= total:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{total}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206 if requested else 200)
            self.send_header("Content-Length", str(total - start))
            self.end_headers()
            body = archive_bytes[start:]
            if httpd.cut_first:
                body, httpd.cut_first = body[: httpd.cut_first], None
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.ranges, httpd.cut_first = [], None
    httpd.url = f"http://127.0.0.1:{httpd.server_port}/UrbanSound8K.tar.gz"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def assert_extracted(dataset_dir):
    assert (dataset_dir / "metadata" / "UrbanSound8K.csv").is_file()
    assert len(list(dataset_dir.glob("audio/fold1/*.wav"))) == 30
    assert not dataset_dir.with_name("UrbanSound8K.extracting").exists()


def md5(data):
    return hashlib.md5(data).hexdigest()


def test_fresh_download(server, archive_bytes, tmp_path):
    dataset_dir = tmp_path / "data" / "UrbanSound8K"
    fetch_dataset(server.url, md5(archive_bytes), dataset_dir)
    assert server.ranges == [None]
    assert_extracted(dataset_dir)


@pytest.mark.parametrize("fraction", [0.4, 1.0])
def test_partial_file_is_resumed(server, archive_bytes, tmp_path, fraction):
    dataset_dir = tmp_path / "data" / "UrbanSound8K"
    dataset_dir.parent.mkdir()
    have = int(len(archive_bytes) * fraction)
    part_path = dataset_dir.parent / "UrbanSound8K.tar.gz.part"
    part_path.write_bytes(archive_bytes[:have])
    fetch_dataset(server.url, md5(archive_bytes), dataset_dir)
    assert server.ranges == [f"bytes={have}-"]
    assert_extracted(dataset_dir)


def test_dropped_connection_is_resumed(server, archive_bytes, tmp_path):
    dataset_dir = tmp_path / "data" / "UrbanSound8K"
    server.cut_first = len(archive_bytes) // 2
    fetch_dataset(server.url, md5(archive_bytes), dataset_dir)
    assert len(server.ranges) == 2
    assert int(server.ranges[1][6:-1]) > 0  # continued, not restarted
    assert_extracted(dataset_dir)


def test_wrong_checksum_is_not_extracted(server, tmp_path):
    dataset_dir = tmp_path / "data" / "UrbanSound8K"
    with pytest.raises(DownloadError, match="MD5 mismatch"):
        fetch_dataset(server.url, "0" * 32, dataset_dir)
    assert not dataset_dir.exists()
