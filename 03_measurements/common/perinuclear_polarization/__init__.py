"""The transcript polarization index (PI) of the paper (Methods, "Transcript and protein polarization").

geometry.py       the ring around one nucleus in which MCP-GFP is measured
background.py     the local background subtracted from it
polarization.py   the index itself
"""

Z_UM = 0.50                  # voxel height (um)
XY_UM = 0.27                 # pixel size (um)
NUCLEUS_DILATE_UM = 0.27     # gap between the segmented nucleus and the ring (um)
SHELL_THICKNESS_UM = 0.81    # thickness of the ring (um): 0.27-1.08 um outside the nucleus
CENTER_N_SLICES = 3          # z-planes measured: the median plane of the nucleus and the planes directly above and below
CH_MEASUREMENT = 1           # MCP-GFP channel of a (Z, C, Y, X) stack
