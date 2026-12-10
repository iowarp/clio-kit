---
title: Slicer3D MCP
description: "Segment CT and other volumes in 3D Slicer in a live view, with the agent working on the same scene."
---

import MCPDetail from '@site/src/components/MCPDetail';

<MCPDetail
  name="Slicer3D"
  icon="🩻"
  category="Utilities"
  description="Segment CT and other volumes in 3D Slicer in a live view, with the agent working on the same scene."
  version="1.0.0"
  actions={["open_view", "run_slicer_script", "export_label_volume", "save_scene", "capture", "view_status"]}
  platforms={["claude", "cursor", "vscode"]}
  keywords={["MCP", "3D Slicer", "segmentation", "CT", "volume", "scientific", "imaging"]}
  license="BSD-3-Clause"
  tools={[{"name": "open_view", "description": "Load a volume and show it in a live 3D Slicer view: three slice views and a\n3D view, with the segment editor the person paints in.\n\nThe first call on a machine makes the engine's environment (about a gigabyte,\nreported as progress) and starts the engine with no window. A volume that is\nalready the open one is shown again as it is. Before loading, the volume's\nexpected peak memory is compared with what is free; when it may not fit, the\nresult says both numbers and the alternatives, and nothing is loaded until the\ncall is repeated with confirm_memory.", "function_name": "open_view"}, {"name": "run_slicer_script", "description": "Run Python on the open scene, as one undo step.\n\nThe person's open view shows the change at once, and one undo there takes the\nwhole script back. A script that raises is undone and returns script_error with\nits last frames. It also runs with no view open.", "function_name": "run_slicer_script"}, {"name": "export_label_volume", "description": "Write every segment into one label volume: an NRRD file of integer labels in\nx, y, z order, with the voxel spacing and origin in its header and the segment\nnames in its `segments` field (label value to name; 0 is background). It is the\nfile every later step reads.", "function_name": "export_label_volume"}, {"name": "save_scene", "description": "Save the whole scene (the volume, the segments and their names) as one file,\nand return its path. The scene is also saved by itself 30 seconds after the last\nchange and when the engine stops; open_view(scene=path) continues it.", "function_name": "save_scene"}, {"name": "capture", "description": "A picture of one of the four views as it is now, with its segments.", "function_name": "capture"}, {"name": "view_status", "description": "For the live view: returns once the scene's revision passes `since` (or after\na short wait), with the segment names and voxel counts, the open volume and\nwhere the engine runs. When the engine has gone it says so, with the reason.", "function_name": "view_status"}]}
>

{/* clio-kit:usage:start */}

### Usage

Available tools: `open_view`, `run_slicer_script`, `export_label_volume`, `save_scene`, `capture`, `view_status`.

Inspect the tool input schema in your MCP client before calling it. Use a small known input, check the result and any reported errors, then expand to the intended workload.

{/* clio-kit:usage:end */}

</MCPDetail>
