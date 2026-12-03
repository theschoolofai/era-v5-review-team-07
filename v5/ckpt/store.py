"""Where committed checkpoints live: a shared file system (the default) or an S3-compatible object store (ADR 0001 §2).

In simple words: the checkpoint code only talks to this small interface: put a file, get a file, read and
write a small JSON, list, delete. Which store is used depends only on the path, so the same code runs on bare
metal and on any cloud:
- a plain path is a folder on a file system that every node mounts (NFS, Lustre, GPFS, CephFS, or one disk in a
  test). This needs nothing beyond POSIX; fencing uses an exclusive-create lock file, which these file systems
  make atomic. `ckpt.py probe-store` checks that at launch.
- `s3://bucket/prefix` is any S3-compatible object store (a self-hosted one such as MinIO on bare metal, or a
  cloud's), reached with the S3 API.
Both are tested: every unit test runs on the folder store, the checkpoint tests also against an S3 emulator, and
the Docker drills run on either (`run_sim.py --store folder|s3`).

    open_store("/shared/ckpt")             -> LocalStore (a shared file system)
    open_store("s3://bucket/prefix")       -> S3Store (endpoint from V5_S3_ENDPOINT)

S3 specifics handled here:
- no rename and no append: JSON pointers are overwritten whole; commits.jsonl is read-modify-written by rank 0
  only, which is the one writer;
- every object carries its sha256 in metadata, and S3 is asked to store a SHA256 checksum it verifies on
  upload. verify(key) either re-reads the object and hashes it ("full") or compares the stored checksum
  ("head", cheap for TB-size checkpoints);
- multipart upload above 64 MB, retries with backoff (botocore standard mode handles 503 SlowDown);
- conditional writes (fencing, ADR 0001 §3): put_json_if writes only if the object is still the version we
  read, else it raises Conflict. S3 does this itself (If-Match / If-None-Match on PutObject); the folder
  version uses a lock file and compares the file's sha256. commits.jsonl is appended the same way, so two
  writers can never lose each other's line.
"""
import base64
import contextlib
import hashlib
import json
import os
import shutil
import socket
import time
import uuid


class Conflict(Exception):
    """A conditional write lost: the object changed since we read it (another writer got there first)."""


def _sha_file(path: str) -> tuple:
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


class LocalStore:
    kind = "local"

    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def _p(self, key):
        return os.path.join(self.root, key)

    def put_file(self, src: str, key: str) -> tuple:
        """Copy through a temp name, so a reader never sees half a file. Returns (sha256, bytes)."""
        dst = self._p(key)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        h = hashlib.sha256()
        n = 0
        tmp = dst + ".part"
        with open(src, "rb") as fi, open(tmp, "wb") as fo:
            for chunk in iter(lambda: fi.read(1 << 20), b""):
                h.update(chunk)
                fo.write(chunk)
                n += len(chunk)
            fo.flush()
            os.fsync(fo.fileno())
        os.replace(tmp, dst)
        with open(self._sum_path(key), "w") as f:            # the "head" checksum, like S3's object metadata (C3)
            f.write(h.hexdigest())
        return h.hexdigest(), n

    def _sum_path(self, key: str) -> str:
        """Where put_file keeps the sha256 it computed: a hidden file next to the object (never in a listing filter
        on step files, never downloaded: restore and export fetch only the names in MANIFEST.json)."""
        d, b = os.path.split(self._p(key))
        return os.path.join(d, f".{b}.sha256")

    def get_file(self, key: str, dst: str) -> tuple:
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        shutil.copyfile(self._p(key), dst)
        return _sha_file(dst)

    def sha256(self, key: str, mode: str = "full") -> str:
        """full: re-read the file and hash it. head: the sha256 recorded by put_file (cheap; like S3Store, it trusts
        the upload). An object written without put_file has no record and is hashed in full."""
        if not self.exists(key):
            return None
        if mode == "head" and os.path.exists(self._sum_path(key)):
            with open(self._sum_path(key)) as f:
                return f.read().strip()
        return _sha_file(self._p(key))[0]

    def exists(self, key: str) -> bool:
        return os.path.exists(self._p(key))

    def get_json(self, key: str):
        with open(self._p(key)) as f:
            return json.load(f)

    @staticmethod
    def _read(path: str):
        try:
            with open(path) as f:
                return f.read()
        except FileNotFoundError:
            return None

    @staticmethod
    def _owner_dead(token: str, age: float, stale_s: float) -> bool:
        """Is the writer that holds a lock gone? Same host: only if its process no longer exists (a live writer that
        is merely slow, e.g. a GC pause or an NFS stall, keeps its lock). Another host: we cannot see its processes,
        so a lock older than stale_s counts as dead (ponytail: time-based across hosts; a heartbeat would close it)."""
        host, _, pid = (token or "").partition(":")
        if host == socket.gethostname() and pid.split(":")[0].isdigit():
            try:
                os.kill(int(pid.split(":")[0]), 0)
                return False
            except ProcessLookupError:
                return True
            except PermissionError:
                return False
        return age > stale_s

    @contextlib.contextmanager
    def _lock(self, key: str, stale_s: float = 30.0):
        """One writer at a time for `key`, also across containers on a shared folder: creating a file with
        O_EXCL is atomic. The lock file holds its owner's token (host:pid:random). A lock whose owner is dead is
        broken (_owner_dead). Yields held(): True while the lock is still ours; release removes only our own lock.
        Review Team 7, C2: the lock was broken after 30 s even while its writer was alive, and that writer's release
        then deleted the next writer's lock."""
        lk = self._p(key) + ".lock"
        os.makedirs(os.path.dirname(lk), exist_ok=True)
        token = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex}"
        t0 = time.time()
        while True:
            try:
                fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, "w") as f:
                    f.write(token)
                    f.flush()
                    os.fsync(f.fileno())
                break
            except FileExistsError:
                try:
                    age = time.time() - os.path.getmtime(lk)
                except FileNotFoundError:
                    continue
                old = self._read(lk)
                # an owner writes its token right after the create; an empty file younger than 1 s is still being written
                if (old or age > 1.0) and self._owner_dead(old, age, stale_s):
                    # break by rename: of two breakers only one moves it; then make sure we moved the dead owner's
                    # lock, not a fresh one taken in between (put that one back: link fails if a newer one exists)
                    moved = f"{lk}.broken.{uuid.uuid4().hex}"
                    try:
                        os.rename(lk, moved)
                    except FileNotFoundError:
                        continue
                    if self._read(moved) != old:
                        with contextlib.suppress(FileExistsError):
                            os.link(moved, lk)
                    os.unlink(moved)
                    continue
                if time.time() - t0 > 2 * stale_s:
                    raise TimeoutError(f"lock {lk} still held after {2 * stale_s:.0f} s by {old!r}")
                time.sleep(0.01)
        try:
            yield lambda: self._read(lk) == token
        finally:
            if self._read(lk) == token:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(lk)

    def get_json_ver(self, key: str) -> tuple:
        """(object, version), or (None, None) if it does not exist. The version is the file's sha256."""
        if not self.exists(key):
            return None, None
        with open(self._p(key), "rb") as f:
            b = f.read()
        return json.loads(b), hashlib.sha256(b).hexdigest()

    def put_json_if(self, key: str, obj, ver) -> str:
        """Write only if `key` is still at version `ver` (None: only if it does not exist). Returns the new
        version; raises Conflict if someone else wrote it first."""
        with self._lock(key) as held:
            now = self.get_json_ver(key)[1]
            if now != ver:
                raise Conflict(f"{key}: expected version {ver}, found {now}")
            if not held():                       # our lock was broken (we looked dead): another writer may be in here
                raise Conflict(f"{key}: lost the lock before writing")
            self.put_json(key, obj)
            return self.get_json_ver(key)[1]

    def put_json(self, key: str, obj) -> None:
        p = self._p(key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = f"{p}.tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=1, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)

    def get_text(self, key: str) -> str:
        with open(self._p(key)) as f:
            return f.read()

    def append_line(self, key: str, line: str) -> None:
        p = self._p(key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with self._lock(key), open(p, "a") as f:
            f.write(line.rstrip("\n") + "\n")
            f.flush()
            os.fsync(f.fileno())

    def list(self, prefix: str = "") -> list:
        """Every object under prefix: [{key, size, mtime}]."""
        base = self._p(prefix)
        out = []
        for dp, _, files in os.walk(base):
            for n in files:
                full = os.path.join(dp, n)
                out.append({"key": os.path.relpath(full, self.root), "size": os.path.getsize(full),
                            "mtime": os.path.getmtime(full)})
        return out

    def delete_prefix(self, prefix: str) -> None:
        shutil.rmtree(self._p(prefix), ignore_errors=True)

    def corrupt_for_test(self, key: str, offset: int = 100) -> None:
        with open(self._p(key), "r+b") as f:
            f.seek(offset)
            b = f.read(1)
            f.seek(offset)
            f.write(bytes([b[0] ^ 0xFF]))

    def local_path(self, key: str):
        """A real path DCP can read directly, or None (S3)."""
        return self._p(key)


class S3Store:
    kind = "s3"

    def __init__(self, url: str):
        import boto3
        from botocore.config import Config
        rest = url[len("s3://"):]
        self.bucket, _, self.prefix = rest.partition("/")
        self.prefix = self.prefix.strip("/")
        # S3 API, any S3-compatible store. Endpoint, region and keys are optional settings; unset, the library's
        # default chain applies (on a cloud node: the node's own role, so no key is ever written down).
        opt = {"endpoint_url": os.environ.get("V5_S3_ENDPOINT"), "region_name": os.environ.get("V5_S3_REGION"),
               "aws_access_key_id": os.environ.get("V5_S3_ACCESS_KEY"),
               "aws_secret_access_key": os.environ.get("V5_S3_SECRET_KEY")}
        self.s3 = boto3.client("s3", **{k: v for k, v in opt.items() if v},
                               config=Config(retries={"max_attempts": 10, "mode": "standard"}))
        from boto3.s3.transfer import TransferConfig
        self.tx = TransferConfig(multipart_threshold=64 * 2 ** 20, multipart_chunksize=64 * 2 ** 20,
                                 max_concurrency=int(os.environ.get("V5_S3_CONCURRENCY", "16")))

    def _k(self, key):
        return f"{self.prefix}/{key}" if self.prefix else key

    def put_file(self, src: str, key: str) -> tuple:
        sha, n = _sha_file(src)
        self.s3.upload_file(src, self.bucket, self._k(key), Config=self.tx,
                            ExtraArgs={"Metadata": {"sha256": sha}, "ChecksumAlgorithm": "SHA256"})
        return sha, n

    def get_file(self, key: str, dst: str) -> tuple:
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        self.s3.download_file(self.bucket, self._k(key), dst, Config=self.tx)
        return _sha_file(dst)

    def sha256(self, key: str, mode: str = "full") -> str:
        """full: stream the object and hash it. head: trust the sha256 stored at upload (cheap)."""
        from botocore.exceptions import ClientError
        try:
            if mode == "head":
                return self.s3.head_object(Bucket=self.bucket, Key=self._k(key))["Metadata"].get("sha256")
            body = self.s3.get_object(Bucket=self.bucket, Key=self._k(key))["Body"]
            h = hashlib.sha256()
            for chunk in iter(lambda: body.read(1 << 20), b""):
                h.update(chunk)
            return h.hexdigest()
        except ClientError:
            return None

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError
        try:
            self.s3.head_object(Bucket=self.bucket, Key=self._k(key))
            return True
        except ClientError:
            return False

    def get_json(self, key: str):
        return json.loads(self.get_text(key))

    def _get_ver(self, key: str) -> tuple:
        """(bytes, ETag), or (None, None) if the object does not exist."""
        from botocore.exceptions import ClientError
        try:
            r = self.s3.get_object(Bucket=self.bucket, Key=self._k(key))
        except ClientError as e:
            if e.response["Error"]["Code"] in ("NoSuchKey", "404"):
                return None, None
            raise
        return r["Body"].read(), r["ETag"]

    def _put_if(self, key: str, body: bytes, ver) -> str:
        """PutObject with If-Match (or If-None-Match: * for a new object). S3 answers 412 if the object
        changed since we read it, and 409 if another conditional write to it is in progress."""
        from botocore.exceptions import ClientError
        cond = {"IfMatch": ver} if ver else {"IfNoneMatch": "*"}
        try:
            r = self.s3.put_object(Bucket=self.bucket, Key=self._k(key), Body=body, **cond,
                                   ChecksumSHA256=base64.b64encode(hashlib.sha256(body).digest()).decode())
        except ClientError as e:
            code = e.response["Error"]["Code"]
            if code in ("PreconditionFailed", "ConditionalRequestConflict") or \
                    e.response["ResponseMetadata"].get("HTTPStatusCode") in (409, 412):
                raise Conflict(f"{key}: {code} (expected version {ver})") from e
            raise
        return r["ETag"]

    def get_json_ver(self, key: str) -> tuple:
        body, ver = self._get_ver(key)
        return (None, None) if body is None else (json.loads(body), ver)

    def put_json_if(self, key: str, obj, ver) -> str:
        return self._put_if(key, json.dumps(obj, indent=1, sort_keys=True).encode(), ver)

    def put_json(self, key: str, obj) -> None:
        body = json.dumps(obj, indent=1, sort_keys=True).encode()
        self.s3.put_object(Bucket=self.bucket, Key=self._k(key), Body=body,
                           ChecksumSHA256=base64.b64encode(hashlib.sha256(body).digest()).decode())

    def get_text(self, key: str) -> str:
        return self.s3.get_object(Bucket=self.bucket, Key=self._k(key))["Body"].read().decode()

    def append_line(self, key: str, line: str) -> None:
        """S3 has no append: read, add, write back only if nobody wrote in between (else read again).
        A plain read-modify-write would drop the other writer's line."""
        for i in range(20):
            old, ver = self._get_ver(key)
            try:
                self._put_if(key, (old or b"") + (line.rstrip("\n") + "\n").encode(), ver)
                return
            except Conflict:
                time.sleep(0.05 * (i + 1))
        raise Conflict(f"{key}: append lost 20 times in a row")

    def list(self, prefix: str = "") -> list:
        out = []
        pfx = self._k(prefix)
        for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=pfx):
            for o in page.get("Contents", []):
                key = o["Key"][len(self.prefix) + 1:] if self.prefix else o["Key"]
                out.append({"key": key, "size": o["Size"], "mtime": o["LastModified"].timestamp()})
        return out

    def delete_prefix(self, prefix: str) -> None:
        keys = [{"Key": self._k(o["key"])} for o in self.list(prefix.rstrip("/") + "/")]
        for i in range(0, len(keys), 1000):
            self.s3.delete_objects(Bucket=self.bucket, Delete={"Objects": keys[i:i + 1000], "Quiet": True})

    def corrupt_for_test(self, key: str, offset: int = 100) -> None:
        body = bytearray(self.s3.get_object(Bucket=self.bucket, Key=self._k(key))["Body"].read())
        body[offset] ^= 0xFF
        meta = self.s3.head_object(Bucket=self.bucket, Key=self._k(key))["Metadata"]
        self.s3.put_object(Bucket=self.bucket, Key=self._k(key), Body=bytes(body), Metadata=meta)

    def local_path(self, key: str):
        return None


def open_store(url: str):
    return S3Store(url) if url.startswith("s3://") else LocalStore(url)


def join(*parts) -> str:
    return "/".join(p.strip("/") for p in parts if p)


def wait_for(fn, timeout_s: float, poll_s: float = 0.05):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        v = fn()
        if v:
            return v
        time.sleep(poll_s)
    return None
