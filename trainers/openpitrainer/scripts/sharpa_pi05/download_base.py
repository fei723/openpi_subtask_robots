"""Download pi05 JAX weights, verifying official GCS MD5/CRC32C checksums."""

import argparse
import base64
import concurrent.futures
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def md5(path):
    h = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return base64.b64encode(h.digest()).decode()


def verified(path, item):
    if not path.is_file() or path.stat().st_size != int(item["size"]):
        return False
    if "md5Hash" in item:
        return md5(path) == item["md5Hash"]
    import google_crc32c

    checksum = google_crc32c.Checksum()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            checksum.update(block)
    return base64.b64encode(checksum.digest()).decode() == item["crc32c"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.resource_root.mkdir(parents=True, exist_ok=True)
    manifest = args.resource_root / "pi05_gcs_manifest.json"
    if not manifest.exists():
        url = "https://storage.googleapis.com/storage/v1/b/openpi-assets/o?prefix=checkpoints%2Fpi05_base%2F&fields=items(name,size,md5Hash,crc32c),nextPageToken&maxResults=1000"
        data = urllib.request.urlopen(url, timeout=120).read()
        payload = json.loads(data)
        if payload.get("nextPageToken"):
            raise RuntimeError("Unexpected paginated model manifest")
        manifest.write_bytes(data)
    items = json.loads(manifest.read_text())["items"]
    prefix = "checkpoints/pi05_base/"
    progress = {x["name"]: 0 for x in items}

    def fetch(item):
        name = item["name"]
        size = int(item["size"])
        relative = name.removeprefix(prefix)
        path = args.output / relative
        part = path.with_name(path.name + ".part")
        path.parent.mkdir(parents=True, exist_ok=True)
        if verified(path, item):
            progress[name] = size
            return
        if size == 0:
            part.touch()
        mirror = "https://hf-mirror.com/beiyurobotics/pi05_base/resolve/main/" + relative
        official = "https://storage.googleapis.com/openpi-assets/" + name
        # Small metadata files can be denied by the mirror's endpoint rules.
        url = official if size < 1024 * 1024 else mirror
        for attempt in range(12):
            try:
                offset = part.stat().st_size if part.exists() else 0
                if offset > size:
                    part.unlink()
                    offset = 0
                progress[name] = offset
                if offset < size:
                    req = urllib.request.Request(
                        url,
                        headers={
                            "Range": f"bytes={offset}-",
                            "Accept-Encoding": "identity",
                        },
                    )
                    with urllib.request.urlopen(req, timeout=90) as response:
                        if offset and response.status != 206:
                            offset = 0
                        with part.open("ab" if offset else "wb") as output:
                            while block := response.read(1 << 20):
                                output.write(block)
                                offset += len(block)
                                progress[name] = offset
                if not verified(part, item):
                    part.unlink(missing_ok=True)
                    raise ValueError("Official size/checksum verification failed")
                part.replace(path)
                print("VERIFIED " + relative, flush=True)
                return
            except Exception as error:
                print(f"RETRY {attempt + 1} {relative}: {error}", flush=True)
                if isinstance(error, urllib.error.HTTPError) and error.code in (
                    403,
                    404,
                ):
                    url = official
                time.sleep(min(30, 2**attempt))
        raise RuntimeError("Download failed: " + relative)

    # Initial counters include resumed bytes so the speed estimate is not inflated.
    for x in items:
        path = args.output / x["name"].removeprefix(prefix)
        part = path.with_name(path.name + ".part")
        progress[x["name"]] = (
            path.stat().st_size if path.exists() else part.stat().st_size if part.exists() else 0
        )
    total = sum(int(x["size"]) for x in items)
    previous = sum(progress.values())
    tick = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, x) for x in sorted(items, key=lambda x: -int(x["size"]))]
        while not all(f.done() for f in futures):
            time.sleep(15)
            now = time.monotonic()
            done = sum(progress.values())
            rate = max(0, done - previous) / (now - tick)
            print(
                json.dumps(
                    {
                        "GiB": round(done / 2**30, 3),
                        "total_GiB": round(total / 2**30, 3),
                        "percent": round(100 * done / total, 2),
                        "MiB_s": round(rate / 2**20, 2),
                        "eta_minutes": round((total - done) / rate / 60, 1) if rate else None,
                    }
                ),
                flush=True,
            )
            previous, tick = done, now
        for future in futures:
            future.result()
    (args.output / "DOWNLOAD_VERIFIED.json").write_text(
        json.dumps(
            {"source": "HF mirror plus official GCS metadata fallback", "files": items},
            indent=2,
        )
    )
    # PaliGemma tokenizer uses OpenPI's standard cache location.
    tokenizer = args.resource_root.parent / "cache/big_vision/paligemma_tokenizer.model"
    tokenizer.parent.mkdir(parents=True, exist_ok=True)
    expected = "FCCtyYVnIKVZ6KhyhLGV4g=="
    if not tokenizer.exists() or md5(tokenizer) != expected:
        part = tokenizer.with_suffix(".part")
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model", part
        )
        if md5(part) != expected:
            raise ValueError("Tokenizer MD5 mismatch")
        part.replace(tokenizer)
    print("DOWNLOAD_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
