"""fom_data.py: load FOM snapshot data written by finger_fom / run_batch.py."""

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sps

PER_STEP = ["t", "e", "v", "a", "u", "fint", "fint_e"]  # one row per saved step
PER_RUN = ["e0", "v0"]                                   # initial state of each run
CONSTANT = ["e_ref", "fbdy", "B"]                        # identical for every run


def load_run(run_dir):
    """All arrays of one run folder, opened lazily (memory-mapped)."""
    run_dir = Path(run_dir)
    run = {"name": run_dir.name, "dir": run_dir,
           "info": json.loads((run_dir / "info.json").read_text())}
    for key in PER_STEP + PER_RUN + CONSTANT:
        path = run_dir / f"{key}.npy"
        if path.exists():
            run[key] = np.load(path, mmap_mode="r")
    return run


def load_mass(path, n_nodes):
    """Scalar mass matrix [m_ij] (n_nodes x n_nodes) as a sparse matrix."""
    coo = np.loadtxt(path, comments="#", ndmin=2)
    rows, cols = coo[:, 0].astype(int), coo[:, 1].astype(int)
    return sps.csr_matrix((coo[:, 2], (rows, cols)), shape=(n_nodes, n_nodes))


def load_dataset(dataset_dir, sets=("train",)):
    """Load every finished run of the given sets, plus constants and mesh info.

    Returns
      runs  : dict "set/name" -> run dict (from load_run)
      const : e_ref, fbdy, B (checked identical across runs) and mass
      mesh  : node/DOF index sets: base, track, clamped, free
    """
    dataset_dir = Path(dataset_dir).expanduser()
    runs = {}
    for s in sets:
        for run_dir in sorted((dataset_dir / s).iterdir()):
            if (run_dir / "info.json").exists():        # skip unfinished runs
                runs[f"{s}/{run_dir.name}"] = load_run(run_dir)
    if not runs:
        raise FileNotFoundError(f"no finished runs in {dataset_dir} for {sets}")

    first = next(iter(runs.values()))
    const = {key: np.asarray(first[key]) for key in CONSTANT}
    for name, run in runs.items():
        for key in CONSTANT:
            diff = np.abs(np.asarray(run[key]) - const[key]).max()
            scale = np.abs(const[key]).max()
            if diff > 1e-10 * scale:
                raise ValueError(f"{key} differs in {name} by {diff:.3e} "
                                 f"(scale {scale:.3e}): mixed setups")

    n_nodes = first["info"]["n_nodes"]
    const["mass"] = load_mass(first["dir"] / "mass_coo.txt", n_nodes)

    repo_root = dataset_dir.parents[2]                   # .../soft_finger/runs/<dataset>
    mesh_stem = str(repo_root / first["info"]["mesh"])
    base = np.loadtxt(mesh_stem + ".base.txt", comments="#", dtype=int, ndmin=1)
    track = int(np.loadtxt(mesh_stem + ".track.txt", comments="#", dtype=int, ndmin=1)[0])
    clamped = np.sort(np.concatenate([3 * base + c for c in range(3)]))
    free = np.setdiff1d(np.arange(3 * n_nodes), clamped)
    mesh = {"stem": mesh_stem, "n_nodes": n_nodes, "base": base,
            "track": track, "clamped": clamped, "free": free,
            "n_clamped_nodes": base.size,
            "n_free_nodes": n_nodes - base.size,
            "n_clamped_dofs": clamped.size,
            "n_free_dofs": free.size}
    return runs, const, mesh


def stack(runs, key, rows=None):
    """Stack one quantity of several runs into a snapshot matrix.

    Columns are snapshots (run after run); rows are coordinates, optionally
    restricted to `rows` (e.g. the free DOFs). Also returns where each run
    ends, so per-run segments can be recovered: run k is columns
    ends[k-1]:ends[k].
    """
    blocks = [np.asarray(run[key]) for run in runs.values()]
    if rows is not None:
        blocks = [b[:, rows] for b in blocks]
    X = np.vstack(blocks).T
    ends = np.cumsum([b.shape[0] for b in blocks])
    return X, ends