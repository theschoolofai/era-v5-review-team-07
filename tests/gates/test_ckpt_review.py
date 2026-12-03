"""Team 7 review gate for v5/ckpt (ckpt.py, store.py, candidates.py).
Run: PYTHONPATH=. python -m pytest -q tests/gates/test_ckpt_review.py

Device: one GPU if there is one (else CPU). A test that needs two GPUs (NCCL, one process per GPU) is skipped below 2.
Stores: every Checkpointer test runs on the folder store and on S3 (moto server on localhost; skipped without moto).
Each finding of the review (C1..C7) has a test named after it that fails on the code before its fix."""
import json
import os
import socket
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import conftest  # noqa: E402,F401  (events stub; spawned children import this module before pytest's conftest)

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

from v5.ckpt import ckpt as C  # noqa: E402
from v5.ckpt.candidates import pick_candidates  # noqa: E402
from v5.ckpt.store import Conflict, LocalStore, open_store  # noqa: E402

DEV = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
need_2_gpus = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs (NCCL refuses two ranks on one GPU)")


# ----------------------------------------------------------------------------- helpers

class Loader:
    def __init__(self, n=0):
        self.n, self.skip = n, 0

    def state_dict(self):
        return {"n": self.n, "manifest": "m1"}

    def load_state_dict(self, st):
        if st["manifest"] != "m1":
            raise ValueError("other shard list")
        self.n = st["n"]

    def next_batch_id(self):
        return self.n

    def add_skip(self, k):
        self.skip += k


X = torch.randn(5, 8, generator=torch.Generator().manual_seed(1))


def probe(m):
    with torch.no_grad():
        p = next(m.parameters())
        return float(m(X.to(p.device)).pow(2).mean())


def make(seed=0, dev=DEV):
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4)).to(dev)
    return m, torch.optim.AdamW(m.parameters(), lr=1e-3)


def train(m, o, loader, k=2):
    dev = next(m.parameters()).device
    for _ in range(k):
        o.zero_grad()
        m(torch.randn(5, 8, device=dev)).sum().backward()
        o.step()
        loader.n += 1


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def s3_endpoint():
    moto = pytest.importorskip("moto.server")
    boto3 = pytest.importorskip("boto3")
    port = _free_port()
    srv = moto.ThreadedMotoServer(ip_address="127.0.0.1", port=port)
    srv.start()
    env = {"V5_S3_ENDPOINT": f"http://127.0.0.1:{port}", "V5_S3_REGION": "us-east-1",
           "V5_S3_ACCESS_KEY": "test", "V5_S3_SECRET_KEY": "test"}           # moto accepts any key
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)                                                     # spawned ranks inherit it
    boto3.client("s3", endpoint_url=env["V5_S3_ENDPOINT"], region_name="us-east-1",
                 aws_access_key_id="test", aws_secret_access_key="test").create_bucket(Bucket="ckpt-test")
    yield env["V5_S3_ENDPOINT"]
    for k, v in old.items():
        os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    srv.stop()


@pytest.fixture(params=["local", "s3"])
def remote(request, tmp_path):
    """The remote root of a run: a folder, or a fresh prefix in the moto bucket."""
    if request.param == "local":
        return str(tmp_path / "remote")
    request.getfixturevalue("s3_endpoint")
    return f"s3://ckpt-test/{tmp_path.name}"


def saved_run(tmp_path, remote, steps=(2, 4), **kw):
    m, o = make()
    for k in kw.get("frozen_keys", ()):                                        # a frozen tensor is not trained
        m.get_parameter(k).requires_grad_(False)
    L = Loader()
    ck = C.Checkpointer("r", str(tmp_path / "loc0"), remote, **kw)
    for s in steps:
        train(m, o, L)
        assert ck.save(s, m, o, L, probe) and ck.wait()
    return ck, m, o, L


def checkpointer(tmp_path, remote, name="l1", **kw):
    return C.Checkpointer("r", str(tmp_path / name), remote, **kw)


# ----------------------------------------------------------------------------- candidates.py

def test_candidates_empty_and_single():
    assert pick_candidates([], None) == []
    assert pick_candidates([], {"path": None, "epoch": 1}) == []                 # a claim, no commit yet
    one = [{"step": 5, "path": "main/step_5-e1"}]
    assert pick_candidates(one, {"path": "main/step_5-e1", "step": 5}) == [{"path": "main/step_5-e1", "step": 5}]
    assert pick_candidates(one, None, from_step=6) == []
    assert pick_candidates(one, None, from_step=5) == one


def test_candidates_rollback_picks_newest_of_duplicate_step():
    c = [{"step": 5, "path": "a"}, {"step": 5, "path": "b"}]
    assert pick_candidates(c, None, from_step=5) == [{"step": 5, "path": "b"}]


# ----------------------------------------------------------------------------- fingerprints / digest (dtype audit)

DTYPES = [torch.float32, torch.bfloat16, torch.float16, torch.float64, torch.int64, torch.int32, torch.uint8, torch.bool]


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("dt", DTYPES)
def test_fingerprint_every_dtype_sees_a_one_bit_flip(dt, version):
    t = (torch.arange(64, device=DEV) % 3).to(dt).reshape(8, 8)
    u = t.clone()
    u.view(torch.uint8).view(-1)[-1] ^= 1                                      # lowest bit of the last byte
    assert C.fingerprints({"w": t}, version=version) != C.fingerprints({"w": u}, version=version)


@pytest.mark.parametrize("dt", DTYPES)
def test_fingerprint_same_on_cpu_and_gpu(dt):
    t = (torch.arange(64) % 5).to(dt).reshape(8, 8)
    assert C.fingerprints({"w": t}) == C.fingerprints({"w": t.to(DEV)})


def test_fingerprint_fp64_high_word():
    x = torch.tensor([1.0], dtype=torch.float64, device=DEV)
    y = x.clone()
    y.view(torch.int64)[0] ^= 1 << 40
    assert C.fingerprints({"w": x}) != C.fingerprints({"w": y})


def test_fingerprint_zero_dim_and_empty():
    assert C.fingerprints({"w": torch.tensor(3.0, device=DEV)}) != C.fingerprints({"w": torch.tensor(4.0, device=DEV)})
    assert C.fingerprints({"w": torch.empty(0, 4, device=DEV)}) == {"w": "00000000-00000000"}
    # the digest still tells empty shapes apart (shape is in the digest string)
    assert C.state_digest({"w": torch.empty(0, 4)}) != C.state_digest({"w": torch.empty(4, 0)})


def test_fingerprint_detects_swapped_values():
    t = torch.arange(16, dtype=torch.float32, device=DEV)
    u = t.clone()
    u[[3, 7]] = u[[7, 3]]
    assert C.fingerprints({"w": t}) != C.fingerprints({"w": u})


def test_fingerprint_v1_values_unchanged():
    """Version 1 must stay bit-identical to the original function, or every old checkpoint fails its restore."""
    pinned = {torch.float32: "7a000005-7b0349e3", torch.bfloat16: "0002fa00-24f1fb03",
              torch.float64: "7e80000b-0427b9f0", torch.int64: "00000015-000d4211", torch.bool: "0000000c-0006a10a"}
    for dt, fp in pinned.items():                                              # recorded from the code before C1
        assert C.fingerprints({"w": (torch.arange(6) % 2).to(dt)}, version=1) == {"w": fp}, dt


@pytest.mark.parametrize("pair", [(1.0, None), (-0.0, 1e-45)], ids=["1.0_vs_-0.99999994", "-0.0_vs_denormal"])
def test_fingerprint_v2_closes_the_fp32_wraparound(pair):
    """C1: words were reduced mod 2**31-1 but span 2**32, so x and x + (2**31-1) collided in version 1."""
    a = torch.tensor([pair[0]])
    b = (a.view(torch.int32) + (2 ** 31 - 1)).view(torch.float32) if pair[1] is None else torch.tensor([pair[1]])
    assert C.fingerprints({"w": a}, version=1) == C.fingerprints({"w": b}, version=1)   # the old collision
    assert C.fingerprints({"w": a.to(DEV)}) != C.fingerprints({"w": b.to(DEV)})


def test_fingerprint_memory_is_bounded_for_wide_rows(monkeypatch):
    """C4: FP_CHUNK used to chunk dim 0 only, so a wide row ([1, N], an [E, d, f] expert stack) was one pass:
    ~16x the tensor size in temporaries. Every index tensor must now be at most FP_CHUNK long."""
    seen = []
    real = torch.arange

    def spy(*a, **k):
        r = real(*a, **k)
        seen.append(r.numel())
        return r
    t = torch.randn(1, 1 << 20, device=DEV)
    monkeypatch.setattr(C, "FP_CHUNK", 1 << 16)
    monkeypatch.setattr(torch, "arange", spy)
    C.fingerprints({"w": t})
    monkeypatch.undo()
    assert max(seen) <= 1 << 16


@pytest.mark.parametrize("version", [1, 2])
def test_fingerprint_block_shards_add_up_to_the_full_tensor(version, monkeypatch):
    """The non-contiguous path (column and 2-D block shards, e.g. TP): the pieces' sums add up to the full tensor's,
    also when a piece is split over several passes."""
    monkeypatch.setattr(C, "FP_CHUNK", 8)
    full = torch.randn(6, 10, 3, generator=torch.Generator().manual_seed(2)).to(DEV)
    whole = C._fingerprint_piece(full, (0, 0, 0), tuple(full.shape), version)
    acc = torch.zeros(2, dtype=torch.int64, device=DEV)
    for r0, r1 in [(0, 4), (4, 6)]:
        for c0, c1 in [(0, 3), (3, 7), (7, 10)]:
            acc += C._fingerprint_piece(full[r0:r1, c0:c1], (r0, c0, 0), tuple(full.shape), version)
    assert torch.equal(acc % C.FP_M, whole)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="measures GPU memory")
def test_fingerprint_gpu_memory_for_a_wide_row():
    """C4 measured: a [1, 16M] fp32 row (64 MB) took 1 GB of extra GPU memory before the fix."""
    x = torch.randn(1, 1 << 24, device=DEV)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.max_memory_allocated()
    C.fingerprints({"x": x})
    assert torch.cuda.max_memory_allocated() - base < 300 * 2 ** 20


# ----------------------------------------------------------------------------- store.py

def _store(remote):
    return open_store(remote + "/st")


def test_put_json_if_versions(remote):
    s = _store(remote)
    v1 = s.put_json_if("p.json", {"a": 1}, None)
    with pytest.raises(Conflict):
        s.put_json_if("p.json", {"a": 2}, None)                                # create-only refused
    v2 = s.put_json_if("p.json", {"a": 2}, v1)
    with pytest.raises(Conflict):
        s.put_json_if("p.json", {"a": 3}, v1)                                  # stale version refused
    assert s.get_json_ver("p.json") == ({"a": 2}, v2)


def _append_worker(root, tag, n):
    s = open_store(root)
    for i in range(n):
        s.append_line("log.jsonl", json.dumps({"w": tag, "i": i}))


def _counter_worker(root, n):
    s = open_store(root)
    done = 0
    while done < n:
        cur, ver = s.get_json_ver("c.json")
        try:
            s.put_json_if("c.json", {"n": (cur or {"n": 0})["n"] + 1}, ver)
            done += 1
        except Conflict:
            pass


def _two_procs(target, *args):
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=target, args=a) for a in args]
    for p in ps:
        p.start()
    for p in ps:
        p.join(120)
        assert p.exitcode == 0


def test_append_line_two_processes_lose_nothing(remote):
    n = 100 if remote.startswith("s3") else 200
    _two_procs(_append_worker, (remote + "/st", "a", n), (remote + "/st", "b", n))
    lines = [json.loads(x) for x in _store(remote).get_text("log.jsonl").splitlines()]
    assert len(lines) == 2 * n and {(x["w"], x["i"]) for x in lines} == {(w, i) for w in "ab" for i in range(n)}


def test_conditional_write_two_processes_never_lose_an_update(remote):
    """The fencing primitive under contention: 2 x n read-increment-conditional-writes must end at exactly 2n."""
    n = 50
    _two_procs(_counter_worker, (remote + "/st", n), (remote + "/st", n))
    assert _store(remote).get_json("c.json") == {"n": 2 * n}


def test_lock_is_not_stolen_from_a_live_writer(tmp_path):
    """C2: a slow but live writer (lock file older than stale_s) keeps its lock."""
    s = LocalStore(str(tmp_path))
    lk = s._p("k") + ".lock"
    inside = []
    with s._lock("k"):
        os.utime(lk, (time.time() - 100,) * 2)                                # looks 100 s old
        def other():
            with s._lock("k"):
                inside.append(True)
        th = threading.Thread(target=other, daemon=True)
        th.start()
        th.join(0.5)
        assert not inside, "a second writer entered while the first still holds the lock"
    th.join(5)
    assert inside                                                              # and gets it once released


def test_lock_of_a_dead_process_is_broken(tmp_path):
    s = LocalStore(str(tmp_path))
    p = mp.get_context("spawn").Process(target=time.sleep, args=(0,))
    p.start()
    p.join()
    with open(s._p("k") + ".lock", "w") as f:
        f.write(f"{socket.gethostname()}:{p.pid}:dead")
    t0 = time.time()
    assert s.put_json_if("k", {"a": 1}, None)
    assert time.time() - t0 < 2                                                # no 30 s wait for a dead owner


def test_lock_of_another_host_is_broken_only_when_stale(tmp_path):
    s = LocalStore(str(tmp_path))
    with open(s._p("k") + ".lock", "w") as f:
        f.write("some-other-host:123:x")
    t0 = time.time()
    with s._lock("k", stale_s=0.5):
        waited = time.time() - t0
    assert 0.4 < waited < 3


def test_release_never_removes_someone_elses_lock(tmp_path):
    s = LocalStore(str(tmp_path))
    lk = s._p("k") + ".lock"
    with s._lock("k") as held:
        assert held()
        with open(lk, "w") as f:                                               # our lock was broken and re-taken
            f.write("some-other-host:1:theirs")
        assert not held()
    assert open(lk).read() == "some-other-host:1:theirs"


def test_put_json_if_refuses_after_losing_the_lock(tmp_path, monkeypatch):
    s = LocalStore(str(tmp_path))
    real = s.get_json_ver

    def steal(key):                                                            # the lock is taken over mid-write
        with open(s._p(key) + ".lock", "w") as f:
            f.write("some-other-host:1:theirs")
        return real(key)
    monkeypatch.setattr(s, "get_json_ver", steal)
    with pytest.raises(Conflict, match="lost the lock"):
        s.put_json_if("k", {"a": 1}, None)
    assert not s.exists("k")


def test_local_store_head_mode_does_not_reread(tmp_path, monkeypatch):
    """C3: LocalStore.sha256 ignored mode, so the SIGTERM path's "head" verify re-read every byte."""
    s = LocalStore(str(tmp_path))
    (tmp_path / "src").write_bytes(b"x" * 1000)
    sha, _ = s.put_file(str(tmp_path / "src"), "d/obj")
    full = s.sha256("d/obj", "full")
    import v5.ckpt.store as S
    monkeypatch.setattr(S, "_sha_file", lambda p: pytest.fail("head mode re-read the file"))
    assert s.sha256("d/obj", "head") == sha == full
    assert [o["key"] for o in s.list("d") if not o["key"].split("/")[-1].startswith(".")] == ["d/obj"]


def test_local_store_head_and_full_after_damage(tmp_path):
    """head trusts the upload (as on S3); full sees damage; an object without a record falls back to full."""
    s = LocalStore(str(tmp_path))
    (tmp_path / "src").write_bytes(bytes(range(256)) * 4)
    sha, _ = s.put_file(str(tmp_path / "src"), "obj")
    s.corrupt_for_test("obj")
    assert s.sha256("obj", "head") == sha and s.sha256("obj", "full") != sha
    s.put_json("j.json", {"a": 1})
    assert s.sha256("j.json", "head") == s.sha256("j.json", "full")
    assert s.sha256("missing", "head") is None


# ----------------------------------------------------------------------------- Checkpointer: save / restore / fencing

def test_round_trip_is_exact(tmp_path, remote):
    ck, m, o, L = saved_run(tmp_path, remote)
    m2, o2 = make(9)
    L2 = Loader()
    info = checkpointer(tmp_path, remote).restore(m2, o2, L2, probe, skip=3)
    assert info["step"] == 4 and not info["resharded"] and L2.n == L.n and L2.skip == 3
    for a, b in zip(m.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(a, b)
    assert C.state_digest({"o": o.state_dict()["state"]}) == C.state_digest({"o": o2.state_dict()["state"]})
    man = open_store(remote + "/r").get_json(info["from_path"] + "/MANIFEST.json")
    assert man["fingerprint"] == C.FP_VERSION


def test_old_v1_checkpoint_still_restores_and_saves(tmp_path, remote, monkeypatch):
    """C1 version flag: a manifest written before the fix (no "fingerprint" field, version-1 digest and frozen values)
    restores, and the next save does not mistake the version change for a changed frozen tensor."""
    monkeypatch.setattr(C, "FP_VERSION", 1)
    saved_run(tmp_path, remote, frozen_keys=("0.bias",))
    st = open_store(remote + "/r")
    rel = st.get_json("latest.json")["path"]
    man = st.get_json(f"{rel}/MANIFEST.json")
    del man["fingerprint"]
    st.put_json(f"{rel}/MANIFEST.json", man)
    monkeypatch.setattr(C, "FP_VERSION", 2)
    m2, o2 = make(9)
    ck = checkpointer(tmp_path, remote, frozen_keys=("0.bias",))
    assert ck.restore(m2, o2, Loader(), probe)["step"] == 4
    assert ck.save(5, m2, o2, Loader(4), probe) and ck.wait()                  # no FrozenChangedError
    assert st.get_json(st.get_json("latest.json")["path"] + "/MANIFEST.json")["fingerprint"] == 2


def test_v1_manifest_with_a_changed_tensor_still_fails(tmp_path, remote, monkeypatch):
    monkeypatch.setattr(C, "FP_VERSION", 1)
    saved_run(tmp_path, remote, steps=(2,))
    st = open_store(remote + "/r")
    rel = st.get_json("latest.json")["path"]
    man = st.get_json(f"{rel}/MANIFEST.json")
    del man["fingerprint"]
    man["state_digest"] = "0" * 64
    st.put_json(f"{rel}/MANIFEST.json", man)
    monkeypatch.setattr(C, "FP_VERSION", 2)
    with pytest.raises(C.CheckpointError):
        checkpointer(tmp_path, remote).restore(*make(9), Loader(), probe)


def test_fresh_run_restore_returns_none(tmp_path, remote):
    assert checkpointer(tmp_path, remote).restore(*make(), Loader(), probe) is None


def test_rollback_to_missing_step_raises(tmp_path, remote):
    saved_run(tmp_path, remote)
    with pytest.raises(C.CheckpointError):
        checkpointer(tmp_path, remote).restore(*make(), Loader(), probe, from_step=3)


def test_old_attempt_is_fenced(tmp_path, remote):
    ck, m, o, L = saved_run(tmp_path, remote)
    checkpointer(tmp_path, remote).restore(*make(1), Loader(), probe)
    ck.save(6, m, o, L, probe)
    assert ck.wait() is False and ck.fenced
    assert open_store(remote + "/r").get_json("latest.json")["step"] == 4


def test_corrupt_newest_falls_back(tmp_path, remote):
    saved_run(tmp_path, remote)
    s = open_store(remote + "/r")
    rel = s.get_json("latest.json")["path"]
    name = next(o["key"] for o in s.list(rel) if o["key"].split("/")[-1].startswith("__0_"))
    s.corrupt_for_test(name)
    assert checkpointer(tmp_path, remote).restore(*make(1), Loader(), probe)["step"] == 2


def test_other_data_manifest_is_refused(tmp_path, remote):
    saved_run(tmp_path, remote)

    class Other(Loader):
        def load_state_dict(self, st):
            raise ValueError("other shard list")
    with pytest.raises(C.DataManifestError):
        checkpointer(tmp_path, remote).restore(*make(1), Other(), probe)


def test_nonfinite_is_never_saved(tmp_path, remote):
    m, o = make()
    with torch.no_grad():
        m[0].weight[0, 0] = float("nan")
    with pytest.raises(C.NonFiniteError):
        checkpointer(tmp_path, remote).save(1, m, o, Loader(), probe)


def test_frozen_change_is_refused_at_save(tmp_path, remote):
    m, o = make()
    ck = checkpointer(tmp_path, remote, frozen_keys=("0.bias",))
    assert ck.save(1, m, o, Loader(), probe) and ck.wait()
    with torch.no_grad():
        m[0].bias += 1
    with pytest.raises(C.FrozenChangedError):
        ck.save(2, m, o, Loader(), probe)


def test_sigterm_save_commits(tmp_path, remote):
    m, o = make()
    ck = checkpointer(tmp_path, remote)
    assert ck.save(1, m, o, Loader(), probe, reason="sigterm") and ck.wait(timeout=60)
    assert open_store(remote + "/r").get_json("latest.json")["step"] == 1


def test_probe_store_passes(remote):
    out = C.probe_store(remote + "/probe")
    assert out["ok"], out


def test_cli_verify_on_empty_run(tmp_path, monkeypatch, capsys):
    """C7: `ckpt.py verify` on a run with no commits raised IndexError (candidates(...)[0])."""
    monkeypatch.setattr("sys.argv", ["ckpt", "verify", "--run", str(tmp_path / "none")])
    assert C.main() == 1
    assert "no committed checkpoint" in capsys.readouterr().out


def test_cli_verify_missing_step_and_good_run(tmp_path, monkeypatch, capsys):
    saved_run(tmp_path, str(tmp_path / "remote"))
    monkeypatch.setattr("sys.argv", ["ckpt", "verify", "--run", str(tmp_path / "remote" / "r"), "--step", "3"])
    assert C.main() == 1 and "at step 3" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["ckpt", "verify", "--run", str(tmp_path / "remote" / "r")])
    assert C.main() == 0 and json.loads(capsys.readouterr().out)["bad"] == []


def test_export_on_empty_run_says_so(tmp_path):
    pytest.importorskip("safetensors")
    with pytest.raises(C.CheckpointError, match="no committed checkpoint"):
        C.export_safetensors(str(tmp_path / "none"), make, probe, str(tmp_path / "out.safetensors"))


@pytest.mark.parametrize("keep,deleted", [(0, 2), (1, 2), (2, 1), (3, 0), (10, 0)])
def test_retention_keep(tmp_path, keep, deleted):
    """C6: keep=0 kept every commit (commits[-0:] is the whole list). latest.json's target is always kept."""
    saved_run(tmp_path, str(tmp_path / "remote"), steps=(2, 4, 6))
    out = C.run_retention(str(tmp_path / "remote" / "r"), keep=keep)
    assert len(out["deleted"]) == deleted and any(p.startswith("main/step_00000006") for p in out["kept"])


def _disk_free(monkeypatch, free):
    import collections
    monkeypatch.setattr(C.shutil, "disk_usage", lambda p: collections.namedtuple("u", "total used free")(1, 1, free))


def test_first_save_checks_free_space(tmp_path, monkeypatch):
    """C5: the check multiplied last_rank_bytes, 0 until the first upload ends, so the first save was never checked."""
    _disk_free(monkeypatch, 0)
    m, o = make()
    assert checkpointer(tmp_path, str(tmp_path / "remote")).save(1, m, o, Loader(), probe) is False


def test_first_save_with_room_goes_ahead(tmp_path, monkeypatch):
    _disk_free(monkeypatch, 1 << 40)
    m, o = make()
    ck = checkpointer(tmp_path, str(tmp_path / "remote"))
    assert ck.save(1, m, o, Loader(), probe) and ck.wait()


# ----------------------------------------------------------------------------- a second process: world 2

def _w2(r, root, remote, port, backend, per_rank_loader=False):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor
    from v5.ckpt import ckpt as CK
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), LOCAL_RANK=str(r), LOCAL_WORLD_SIZE="2")
    dev = torch.device("cuda", r) if backend == "nccl" else DEV                # gloo: both ranks share the one GPU
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    dist.init_process_group(backend, rank=r, world_size=2)
    mesh = init_device_mesh(dev.type, (2,))
    for shape in [(10, 3), (7, 3), (1, 5)]:                                    # even, uneven, length one
        full = torch.randn(*shape, generator=torch.Generator().manual_seed(0)).to(dev)
        assert CK.fingerprints({"w": distribute_tensor(full, mesh, [Shard(0)])}) == CK.fingerprints({"w": full})
    m, o = make(dev=dev)
    L = Loader(3 + r if per_rank_loader else 3)                                # per-rank data positions: loader_global False
    ck = CK.Checkpointer("w2", os.path.join(root, f"loc{r}"), remote)
    train(m, o, L, 1)
    assert ck.save(1, m, o, L, probe) and ck.wait()
    train(m, o, L, 1)
    assert ck.save(2, m, o, L, probe) and ck.wait()
    if not per_rank_loader:
        # C10 at world 2: the newest checkpoint is damaged, so restore tries two candidates; neither may leak its gloo group
        dist.barrier()
        if r == 0:
            st = CK.open_store(remote.rstrip("/") + "/w2")
            rel = st.get_json("latest.json")["path"]
            st.corrupt_for_test(next(o["key"] for o in st.list(rel) if o["key"].split("/")[-1].startswith("__0_")))
        dist.barrier()
        groups = len(dist.distributed_c10d._world.pg_map)
        # one local root for both ranks: they are one node, and restore downloads one copy per node, split by local rank
        info = CK.Checkpointer("w2", os.path.join(root, "res"), remote).restore(*make(5, dev=dev), Loader(), probe)
        assert info["step"] == 1 and not info["resharded"]
        assert len(dist.distributed_c10d._world.pg_map) == groups, "restore leaked a process group"
    dist.destroy_process_group()


def _world2_then_world1(tmp_path, remote, backend):
    mp.spawn(_w2, args=(str(tmp_path), remote, _free_port(), backend), nprocs=2)
    L = Loader()
    info = C.Checkpointer("w2", str(tmp_path / "l1"), remote).restore(*make(7), L, probe)
    # the newest (step 2) was damaged inside the world-2 run, so world 1 falls back to step 1 too
    assert info["step"] == 1 and info["resharded"] and info["saved_world"] == 2 and info["world"] == 1 and L.n == 4


def test_world2_gloo_save_restores_at_world1(tmp_path, remote):
    _world2_then_world1(tmp_path, remote, "gloo")


@need_2_gpus
def test_world2_nccl_save_restores_at_world1(tmp_path, remote):
    _world2_then_world1(tmp_path, remote, "nccl")


def test_world2_per_rank_loader_refuses_world1_without_touching_the_model(tmp_path):
    """C9: the ReshardError came after the model and optimizer were loaded, so when every candidate failed it the
    model was left holding the last rejected checkpoint. Now nothing is loaded."""
    remote = str(tmp_path / "remote")
    mp.spawn(_w2, args=(str(tmp_path), remote, _free_port(), "gloo", True), nprocs=2)
    m, o = make(7)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    with pytest.raises(C.CheckpointError, match="no usable checkpoint"):
        C.Checkpointer("w2", str(tmp_path / "l1"), remote).restore(m, o, Loader(), probe)
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())
    assert not o.state                                                         # optimizer untouched too


# ----------------------------------------------------------------------------- C8, C10, C11 (one process)

def test_probe_on_another_device_class_is_an_env_change(tmp_path, monkeypatch):
    """C8: a device class the checkpoint has no probe loss for (another GPU model, CPU vs GPU) was skipped silently."""
    remote = str(tmp_path / "remote")
    saved_run(tmp_path, remote)
    monkeypatch.setattr(C, "device_class", lambda model=None: "cuda:Some Other GPU")
    with pytest.raises(C.EnvMismatchError, match="device_class"):
        checkpointer(tmp_path, remote).restore(*make(1), Loader(), probe)
    n0 = len(conftest.EVENTS)
    info = checkpointer(tmp_path, remote, "l2").restore(*make(1), Loader(), probe, allow_env_change=True)
    assert info["step"] == 4 and "device_class" in info["env_override"] and not info["probe_recorded"]
    assert any(e == "restore.probe_not_compared" for e, _ in conftest.EVENTS[n0:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_cpu_checkpoint_into_a_gpu_model_needs_allow_env_change(tmp_path):
    """C8 for real: saved on CPU, restored on the GPU."""
    remote = str(tmp_path / "remote")
    m, o = make(dev=torch.device("cpu"))
    ck = checkpointer(tmp_path, remote, "l0")
    assert ck.save(1, m, o, Loader(), probe) and ck.wait()
    with pytest.raises(C.EnvMismatchError, match="device_class"):
        checkpointer(tmp_path, remote).restore(*make(1), Loader(), probe)
    assert checkpointer(tmp_path, remote, "l2").restore(*make(1), Loader(), probe, allow_env_change=True)["step"] == 1


def test_restore_frees_its_group_for_every_candidate(tmp_path, monkeypatch):
    """C10: _restore_group made a new gloo group per candidate tried and never destroyed it (one process: faked)."""
    remote = str(tmp_path / "remote")
    saved_run(tmp_path, remote)
    s = open_store(remote + "/r")
    rel = s.get_json("latest.json")["path"]
    s.corrupt_for_test(next(o["key"] for o in s.list(rel) if o["key"].split("/")[-1].startswith("__0_")))
    made, freed = [], []
    monkeypatch.setattr(C.Checkpointer, "_restore_group", lambda self, man: made.append(object()) or made[-1])
    monkeypatch.setattr(C.dist, "destroy_process_group", lambda g=None: freed.append(g))
    assert checkpointer(tmp_path, remote).restore(*make(1), Loader(), probe)["step"] == 2
    assert len(made) == 2 and freed == made


def test_wait_reports_the_most_recent_save(tmp_path, monkeypatch):
    """C11 (documented, not changed): wait() says whether the LATEST save committed; an earlier failure is in its
    checkpoint.failed event."""
    remote = str(tmp_path / "remote")
    m, o = make()
    ck = checkpointer(tmp_path, remote)
    real = ck.store.put_file
    monkeypatch.setattr(ck.store, "put_file", lambda *a: (_ for _ in ()).throw(OSError("disk gone")))
    n0 = len(conftest.EVENTS)
    assert ck.save(1, m, o, Loader(), probe) and ck.wait() is False
    assert any(e == "checkpoint.failed" and kw.get("cause") == "OSError" for e, kw in conftest.EVENTS[n0:])
    monkeypatch.setattr(ck.store, "put_file", real)
    assert ck.save(2, m, o, Loader(), probe) and ck.wait() is True
