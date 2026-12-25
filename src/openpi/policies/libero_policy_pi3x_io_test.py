import io
import pathlib
import struct
import zipfile

import numpy as np
import pytest

from openpi.policies.libero_policy import _load_point_target_views


def _targets(frames=7, side=5):
    rng = np.random.default_rng(42)
    return {
        "xy": rng.normal(size=(frames, side, side, 2)).astype(np.float16),
        "log_z": rng.normal(size=(frames, side, side, 1)).astype(np.float32),
        "conf": rng.random(size=(frames, side, side, 1)).astype(np.float16),
    }


def _lookup(root, index):
    return _load_point_target_views(str(root), 0, index, (("camera", "."),))


@pytest.mark.parametrize("kind", ["stored", "extra", "compressed", "fortran"])
def test_point_frames(tmp_path, monkeypatch, kind):
    path = tmp_path / "episode_000000.npz"
    arrays = _targets()
    if kind == "extra":
        with zipfile.ZipFile(path, "w") as archive:
            for key, array in arrays.items():
                info = zipfile.ZipInfo(f"{key}.npy")
                info.extra = struct.pack("<HH", 0xCAFE, 3) + b"abc"
                with archive.open(info, "w", force_zip64=True) as member:
                    np.save(member, array)
        with zipfile.ZipFile(path) as archive, path.open("rb") as stream:
            stream.seek(28)
            assert int.from_bytes(stream.read(2), "little") > len(archive.getinfo("xy.npy").extra)
    elif kind == "compressed":
        np.savez_compressed(path, **arrays)
    else:
        if kind == "fortran":
            arrays["log_z"] = np.asfortranarray(arrays["log_z"])
        np.savez(path, **arrays)

    with np.load(path) as archive:
        expected = [archive[key].astype(np.float32) for key in arrays]
    load = np.load
    calls = []

    def track_load(*args, **kwargs):
        calls.append(args[0])
        return load(*args, **kwargs)

    monkeypatch.setattr(np, "load", track_load)
    for index in (0, 3, -1, -7):
        for actual, array in zip(_lookup(tmp_path, index), expected, strict=True):
            assert actual.dtype == np.float32
            assert np.array_equal(actual, array[index][None])
    assert calls == ([path] * 4 if kind in ("compressed", "fortran") else [])
    for index in (-8, 7):
        with pytest.raises(IndexError):
            _lookup(tmp_path, index)


def test_point_frame_read_sizes(tmp_path, monkeypatch):
    path = tmp_path / "episode_000000.npz"
    arrays = _targets(frames=101, side=32)
    np.savez(path, **arrays)
    sizes = [array[0].nbytes for array in arrays.values()]
    reads = []
    handles = []
    original = pathlib.Path.open

    class CountingFile(io.FileIO):
        def read(self, size=-1):
            start = self.tell()
            data = super().read(size)
            reads.append((start, len(data)))
            return data

    def track_open(self, *args, **kwargs):
        if self != path:
            return original(self, *args, **kwargs)
        handle = CountingFile(self, "rb")
        handles.append(handle)
        return handle

    monkeypatch.setattr(pathlib.Path, "open", track_open)
    _lookup(tmp_path, 50)
    assert sum(size for _, size in reads) <= sum(sizes) + 2048
    assert [size for _, size in reads[-3:]] == sizes
    previous = reads[-3:]
    reads.clear()
    _lookup(tmp_path, 51)
    assert reads == [(start + size, size) for start, size in previous]
    assert all(handle.closed for handle in handles)
