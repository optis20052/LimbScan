"""COLMAP models read once while their files stay the same, for the steps that only read them (22 Dec: the dense
workspace's text model took ~0.08 s a read, and the stereo step and the mesh step each read it)."""
import os

_CACHE = {}


def _files_key(d):
    """The files of folder d as (name, inode, mtime, size): changes whenever one of them is written."""
    out = []
    for e in sorted(os.scandir(d), key=lambda e: e.name):
        if e.is_file():
            st = e.stat()
            out.append((e.name, st.st_ino, st.st_mtime_ns, st.st_size))
    return tuple(out)


def read(model_dir):
    """pycolmap.Reconstruction(model_dir), read again only when its files change. Callers must not change it."""
    import pycolmap
    d = str(model_dir)
    key = _files_key(d)
    got = _CACHE.get(d)
    if got is None or got[0] != key:
        got = (key, pycolmap.Reconstruction(d))
        _CACHE[d] = got
    return got[1]
