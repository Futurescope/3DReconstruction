# Third-party Software and Data

This project invokes upstream software and preserves downloaded assets separately under
`.tools/` and `data/`. The application source is separate from the upstream source repositories.

| Component | Source | License / notice |
| --- | --- | --- |
| COLMAP / PyCOLMAP 3.13.0 | https://github.com/colmap/colmap/tree/3.13.0 | BSD-3-Clause and dependency notices |
| Taichi 1.7.4 | https://github.com/taichi-dev/taichi/tree/v1.7.4 | Apache-2.0 |
| OpenMVS 2.4.0 | https://github.com/cdcseacave/openMVS/tree/v2.4.0 | AGPL-3.0, including upstream additional attribution terms |
| trimesh | https://github.com/mikedh/trimesh | MIT |
| NumPy | https://github.com/numpy/numpy | BSD-3-Clause |
| Pillow | https://github.com/python-pillow/Pillow | HPND |
| psutil | https://github.com/giampaolo/psutil | BSD-3-Clause |
| py7zr | https://github.com/miurahr/py7zr | LGPL-2.1-or-later |
| Sceaux Castle sample photographs | https://github.com/openMVG/ImageDataset_SceauxCastle | Photographer: Copyright 2012 Pierre MOULON |

OpenMVS release archives contain further third-party components. Preserve their notices
when redistributing these binaries. Obtain the matching OpenMVS source at the versioned link
above. Sample downloads retain the upstream Readme.txt and record the exact revision in
source.json. Generated demonstration meshes and renders derive from those photographs.

The optional visual verification script uses pyrender, pyglet and SciPy. Consult their package
license files along with the upstream license files when preparing a distribution.
