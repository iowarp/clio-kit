# 3D Slicer MCP server

Segment CT and other volumes in [3D Slicer](https://www.slicer.org/) in a live
view, with the agent working on the same scene as the person.

The server has two halves:

- **The front** speaks MCP over stdio and installs from wheels (`fastmcp`,
  `platformdirs`). It lists its tools with nothing heavy installed.
- **The engine** is one process running 3D Slicer's core
  ([slicer-core](https://pypi.org/project/slicer-core/)) with Kitware's
  [trame-slicer](https://github.com/KitwareMedical/trame-slicer) segmentation
  application, used as it ships and pinned to trame-slicer 2.1.1 and
  slicer-core 5.11.0.6. It holds the scene, renders it with no window, and
  serves the page the view frames.

There is no desktop Slicer to install. This server is not the 3D printing
slicer; that one is [`slicer`](../slicer/README.md).

## Tools

| Tool | For | What it does |
| --- | --- | --- |
| `open_view(path, engine?, engine_address?)` | model, bound to the view | Attaches to or starts the engine, loads the volume (NRRD, NIfTI, MetaImage, DICOM; not slice images), returns its size and spacing |
| `run_slicer_script(code)` | model | Runs Python on the open scene as one undo step |
| `export_label_volume(path, engine?, engine_address?)` | model | Writes the segments as one label volume |
| `save_scene()` | model and view | Saves the scene with its segment names, returns the path |
| `capture(view)` | model | A PNG of the axial, coronal, sagittal or 3d view |
| `view_status(since)` | view only | Returns when the scene changes: segments, voxel counts, where the engine runs |

### One scene, shared

The person paints in the view; the agent runs scripts. Both change the same
scene. Every script runs as one undo step, so the person takes a whole script
back with one undo, and what the person paints is what the next script reads.
A script that raises is undone and returns `script_error` with its last frames.

A script sees `app`, `editor`, `scene`, `np` and `open_volume(path)`, and sets
`result` to return a value:

```python
from trame_slicer.segmentation import SegmentationEffectThreshold

segment = editor.add_empty_segment(segment_name="void")
effect = editor.set_active_effect_type(SegmentationEffectThreshold)
effect.set_threshold_min_max_values((0, 24000))
effect.apply()
editor.deactivate_effect()
result = int(np.count_nonzero(editor.get_segment_labelmap(segment, as_numpy_array=True)))
```

`editor.get_segment_labelmap(id, as_numpy_array=True)` returns the array in
k, j, i order. Effects present: paint, erase, scissors, draw, logical
operators, threshold, islands, smoothing, intensity mask, undo and redo. Grow
from seeds, fill between slices, margin, hollow, level tracing and mask volume
are not in Slicer's core. `slicer.util` is there; `slicer.app` and
`slicer.mrmlScene` are not (use `app` and `scene`).

### The label volume

`export_label_volume` writes an NRRD file of integer labels in x, y, z order,
with the voxel spacing and origin in its header and the segment names in a
`segments` field: a JSON object from each label value to its name (0 is
background). Later steps read this file and never Slicer's own formats.

### Saving and reopening

The scene is saved as one `.mrb` file 30 seconds after the last change, when
`save_scene` is called and when the engine stops. `open_view` returns the
volume path and the scene path for the host to replay, so reopening the view
brings the segments back with their names.

Scenes, engine logs and the endpoint record live in the server's state
folder: `SLICER3D_STATE_DIR` when set; else `slicer3d-state` under
`CLIO_KIT_CACHE_DIR` when a host sets that (a host that confines the server
lets it write there); else clio-kit's state folder for the user. A folder the
server cannot write is refused as `state_not_writable`.

## Where the engine runs

The front takes the first of these that applies, and `view_status` says which:

1. **A call names a running engine.** `open_view` and `export_label_volume`
   take `engine`: the path, on this machine, of the endpoint record a served
   engine wrote (`slicer3d-endpoint.json`: `{"address": "127.0.0.1:PORT",
   "token": "...", "where": "node"}`), downloaded from where it runs. The
   front takes the record into its own state folder (mode 0600), removes the
   downloaded file so the secret is in one place, and attaches. The call's
   paths are then the engine's machine's, and the tools say so to the host
   (`remote_when_set`). Naming the same path again keeps the attachment; a
   record that arrives at that path again (the service was restarted) replaces
   it. An engine this server had started is stopped first, saving its scene.
   This is how an engine served on a cluster through clio-relay is used: relay
   forwards its port to this machine's loopback and its record names the port
   relay planned at the start. A forward that was started again may listen on
   another port; `engine_address` (`127.0.0.1:PORT`, as relay reports it) is
   then given with `engine`, kept beside the record, and outranks the record's
   address until another record is named. The record is never edited. The
   record is downloaded outside the host's workspace (a conversation's scratch
   folder): a host that keeps workspace files as outputs would keep the secret.
2. **A running engine's endpoint is given to the server itself.** A file names it:
   `{"address": "127.0.0.1:PORT", "token": "..."}`, at the path in
   `SLICER3D_ENGINE_ENDPOINT` or at `endpoint.json` in the server's state
   folder. The front attaches and starts nothing. This is how an engine on a
   remote node is used: a service there runs it, its port is forwarded to this
   machine's loopback, and paths are then that node's paths.
3. **Otherwise it starts one on this machine.**

### First use on this machine

Enabling the server installs nothing heavy. The first `open_view` makes the
engine's environment with `uv` under the server's cache folder
(`CLIO_KIT_CACHE_DIR` when the host sets it): about 1 GB, reported as progress.
Supported systems are Linux x86-64, Windows x64 and macOS on Apple silicon;
slicer-core has no wheels for macOS on Intel or Linux on ARM, and the tool says
so there.

macOS: not yet verified, see #454.

On Linux, drawing with no display uses the system's EGL (or OSMesa) library.
Most desktops have it. A minimal server image may not:

```bash
sudo apt install libegl1 libgl1-mesa-dri
```

Without it `open_view` returns `no_renderer` and names the packages.

On Windows the engine draws through the system's OpenGL driver. A machine with
no GPU driver (a cloud VM or a CI runner) has only Windows' OpenGL 1.1, which is
too old, and the engine stops while starting. Mesa's desktop OpenGL driver from
[mesa-dist-win](https://github.com/pal1000/mesa-dist-win) fills that role:
run `systemwidedeploy.cmd 1` from its release, as an administrator.

### Memory

Segmenting a volume peaks at about 3.5 times its size in memory (3.4 was
measured on the threshold effect). Before loading, `open_view` compares that
with the free memory where the engine runs. When it may not fit, the result
says both numbers and the alternatives (a remote node, a crop, a downsampled
copy) and nothing loads until the call is repeated with `confirm_memory=true`.
The figure is a suggestion and nothing enforces it. When the engine dies, the
next call returns `engine_gone` with its exit code, and the call after that
starts a new one.

### The engine's service

The engine binds loopback on a free port. Its token arrives on stdin, never on
the command line, and every route, the page and its WebSocket included, refuses
a request without it (401). The token reaches a host only in the `open_view`
result's `ai.iowarp.clio/service` metadata, for the host's own service route.

## Development

```bash
uv sync --frozen --all-extras --dev
uv run pytest tests/                 # front tests; engine tests skip without an engine
uv run python acceptance/run.py      # XQ1 to XQ12 against a real engine and a browser
```

The acceptance run makes the engine's environment (about 1 GB) and needs
Node.js with Playwright's Chromium.
