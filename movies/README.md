# Movies S1 to S5

Each script says at its top what the movie shows, its inputs and its command. The inputs are available on request.

| Movie | Shows | Scripts in this order |
|---|---|---|
| S1 | K10 transcription in three layers of live epidermis with one image every 5 min | `one_surface_stack.py`, two manual steps (below), `movie1.py` |
| S2 | from the recorded stack to the cells and transcription sites counted in the paper (the field of Fig. 1B) | `prepare.py`, `movie2.py render` (about 1 h on a GPU), `movie2.py encode` |
| S3 | the three basal stem cells 1 to 3 of Fig. 1F | `movie3.py` |
| S4 | one EDU in 3D (the ablated field of Fig. 3G) | `prepare.py`, `movie4.py render` (about 20 min on a GPU), `movie4.py encode` |
| S5 | K10 protein from the top of the epidermis down to the collagen (another region of the image stack of Fig. 4H) | `movie5.py` |

**Manual steps of movie S1 in Fiji:** maximum projections of planes 52-62 (basal), 41-49 (spinous) and 32-40 (granular) cropped to 1130 x 1130
pixels from row 195 and column 44. Then RGB stacks with nuclei in magenta (display range 500-2000) and MCP-GFP in green (2600-6500).

**Environment:** `cellpose` (`requirements.txt`) and Arial in `LIN_FONT_DIR`.
