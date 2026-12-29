"""nuScenes geometry, layout checks, and the BEV dataset.

Keep this package import light. Login-node preflights import
``data.cache`` and ``data.layout``. Importing the dataset here would
load torch, OpenCV, and the nuScenes tables on the login node.
"""
