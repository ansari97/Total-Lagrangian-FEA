#!/usr/bin/env python3
"""
run_to_vtu.py
=============

Convert one saved FOM run (a folder written by finger_fom --out=...) into a
ParaView animation: one .vtu file per frame plus a .pvd file that lists the
frames with their real times. Open the .pvd in ParaView.

Each frame contains the T10 mesh at its current (deformed) position with
point data:
  displacement  e - e_ref                     (m)
  velocity      v                             (m/s)
  tip_force     nodal tip loads B u           (N, nonzero on the tip face)

and, if the run saved internal forces and --forces is given:
  fint_elastic, fint_viscous                  (N)

A tip.csv file with the tracking node's trajectory and the inputs is written
as well, for line plots.

Usage (from the repo root or anywhere):
  python3 run_to_vtu.py --run ../runs/prod_n40x4x4/test/task_t01
  python3 run_to_vtu.py --run ../runs/dev_n20x2x2/train/aprbs_01 --every 2
"""

import argparse
import base64
import json
import os
import struct

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))

VTK_QUADRATIC_TETRA = 24   # same node order as our .ele files (corners, then
                           # midsides of edges 01, 12, 02, 03, 13, 23)


def b64(array):
    """VTK XML 'binary' encoding: base64 of (UInt64 byte count + raw bytes)."""
    raw = np.ascontiguousarray(array).tobytes()
    return base64.b64encode(struct.pack("<Q", len(raw)) + raw).decode("ascii")


def data_array(name, array, vtk_type, ncomp):
    return (f'        <DataArray type="{vtk_type}" Name="{name}" '
            f'NumberOfComponents="{ncomp}" format="binary">\n'
            f"          {b64(array)}\n        </DataArray>\n")


def write_vtu(path, points, cells, point_data):
    n_pts, n_cells = points.shape[0], cells.shape[0]
    offsets = np.arange(1, n_cells + 1, dtype=np.int64) * cells.shape[1]
    types = np.full(n_cells, VTK_QUADRATIC_TETRA, dtype=np.uint8)
    with open(path, "w") as f:
        f.write('<?xml version="1.0"?>\n'
                '<VTKFile type="UnstructuredGrid" version="1.0" '
                'byte_order="LittleEndian" header_type="UInt64">\n'
                '  <UnstructuredGrid>\n'
                f'    <Piece NumberOfPoints="{n_pts}" NumberOfCells="{n_cells}">\n'
                '      <Points>\n')
        f.write(data_array("Points", points.astype("<f8"), "Float64", 3))
        f.write('      </Points>\n      <Cells>\n')
        f.write(data_array("connectivity", cells.astype("<i8"), "Int64", 1))
        f.write(data_array("offsets", offsets.astype("<i8"), "Int64", 1))
        f.write(data_array("types", types, "UInt8", 1))
        f.write('      </Cells>\n      <PointData>\n')
        for name, arr in point_data.items():
            f.write(data_array(name, arr.astype("<f8"), "Float64", 3))
        f.write('      </PointData>\n    </Piece>\n  </UnstructuredGrid>\n'
                '</VTKFile>\n')


def write_pvd(path, entries):
    with open(path, "w") as f:
        f.write('<?xml version="1.0"?>\n'
                '<VTKFile type="Collection" version="0.1" '
                'byte_order="LittleEndian">\n  <Collection>\n')
        for t, name in entries:
            f.write(f'    <DataSet timestep="{t:.6f}" part="0" file="{name}"/>\n')
        f.write('  </Collection>\n</VTKFile>\n')


def main():
    ap = argparse.ArgumentParser(description="Convert a FOM run to ParaView.")
    ap.add_argument("--run", required=True, help="run folder (finger_fom --out)")
    ap.add_argument("--mesh", default=None,
                    help="mesh path without extension (default: from info.json)")
    ap.add_argument("--every", type=int, default=5,
                    help="use every k-th saved snapshot as a frame (default 5)")
    ap.add_argument("--out", default=None,
                    help="output folder (default: <run>/vtu)")
    ap.add_argument("--forces", action="store_true",
                    help="also write elastic and viscous internal forces")
    a = ap.parse_args()

    info = json.load(open(os.path.join(a.run, "info.json")))
    mesh = a.mesh or os.path.join(REPO_ROOT, info["mesh"])
    out = a.out or os.path.join(a.run, "vtu")
    os.makedirs(out, exist_ok=True)

    cells = np.load(mesh + ".npz")["elements"]           # (n_elem, 10), 0-based
    track = int(np.loadtxt(mesh + ".track.txt", comments="#", dtype=int, ndmin=1)[0])
    load = lambda name: np.load(os.path.join(a.run, name), mmap_mode="r")
    t, e, v, u = load("t.npy"), load("e.npy"), load("v.npy"), load("u.npy")
    e_ref, e0, v0, B = load("e_ref.npy"), load("e0.npy"), load("v0.npy"), load("B.npy")
    n_nodes = e_ref.size // 3
    if cells.max() >= n_nodes:
        raise SystemExit("mesh does not match this run (node count differs)")
    with_forces = a.forces and info.get("save_fint", False)
    if a.forces and not with_forces:
        print("note: this run has no internal-force snapshots; --forces ignored")
    if with_forces:
        fint, fint_e = load("fint.npy"), load("fint_e.npy")

    as_nodes = lambda vec: np.asarray(vec).reshape(n_nodes, 3)
    frames = [(-1, 0.0)] + [(k, float(t[k])) for k in range(a.every - 1, len(t), a.every)]
    entries = []
    for count, (k, time) in enumerate(frames):
        if k < 0:                                         # initial state, t = 0
            ek, vk, uk = e0, v0, np.zeros(2)
        else:
            ek, vk, uk = e[k], v[k], u[k]
        pdata = {"displacement": as_nodes(np.asarray(ek) - e_ref),
                 "velocity": as_nodes(vk),
                 "tip_force": as_nodes(B @ np.asarray(uk))}
        if with_forces and k >= 0:
            pdata["fint_elastic"] = as_nodes(fint_e[k])
            pdata["fint_viscous"] = as_nodes(np.asarray(fint[k]) - fint_e[k])
        elif with_forces:
            pdata["fint_elastic"] = np.zeros((n_nodes, 3))
            pdata["fint_viscous"] = np.zeros((n_nodes, 3))
        name = f"frame_{count:05d}.vtu"
        write_vtu(os.path.join(out, name), as_nodes(ek), cells, pdata)
        entries.append((time, name))
    write_pvd(os.path.join(out, "run.pvd"), entries)

    # Tracking-node trajectory and inputs, for line plots.
    tip = np.asarray(e[:, 3 * track:3 * track + 3])
    disp = tip - e_ref[3 * track:3 * track + 3]
    with open(os.path.join(out, "tip.csv"), "w") as f:
        f.write("t,x,y,z,ux,uy,uz,Fx,Fz\n")
        for k in range(len(t)):
            f.write(",".join(f"{val:.9g}" for val in
                             (t[k], *tip[k], *disp[k], *u[k])) + "\n")

    print(f"wrote {len(entries)} frames (t = 0 ... {entries[-1][0]:.3f} s) "
          f"and tip.csv to {out}\nopen {os.path.join(out, 'run.pvd')} in ParaView")


if __name__ == "__main__":
    main()