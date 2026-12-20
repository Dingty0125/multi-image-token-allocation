"""Checksum verification for local public assets."""
import hashlib
from urllib.parse import urlsplit


def valid(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    if entry["sha256"]:
        h = hashlib.sha256()
        expected = entry["sha256"]
    else:
        h = hashlib.sha1(f"blob {entry['size']}\0".encode())
        expected = entry["git_blob"]
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest() == expected


def transfer(client, url, proxies, entry, dest, fetch):
    size = entry["size"]
    headers = {"Accept-Encoding": "identity"}
    if not fetch:
        headers["Range"] = "bytes=0-15"
    with client.get(url, proxies=proxies, headers=headers, stream=True, timeout=(8, 45)) as r:
        r.raise_for_status()
        host = urlsplit(r.url).hostname
        if not fetch:
            if r.status_code == 206:
                if r.headers.get("Content-Range") != f"bytes 0-15/{size}":
                    raise ValueError("wrong range")
            elif r.status_code != 200 or r.headers.get("Content-Length") != str(size):
                raise ValueError("unknown or wrong length")
            if len(r.raw.read(16)) != 16:
                raise ValueError("short response")
            return host
        if r.status_code != 200 or int(r.headers.get("Content-Length", size)) != size:
            raise ValueError("wrong size")
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_name(dest.name + ".part")
        written = 0
        with partial.open("wb") as out:
            for chunk in r.iter_content(2**20):
                written += len(chunk)
                if written > size:
                    raise ValueError("oversized response")
                out.write(chunk)
        if not valid(partial, entry):
            raise ValueError("checksum mismatch")
        partial.replace(dest)
        return host
