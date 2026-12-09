"""
microsam2 -- micro-sam 2 (SAM2) segmentation of 3D volumes (notebook
X_microsam2_segmentation).

micro-sam 2.0 (Archit et al., computational-cell-analytics/micro-sam) puts
the SAM2 video model behind its microscopy tools: the image encoder runs per
slice, a decoder finetuned on light microscopy (``hvit_*_cells``) or electron
microscopy (``hvit_s_em_*``) turns the embeddings into 3D instances, and the
video predictor follows a clicked object from slice to slice.

Modules
-------
volume    one channel of an .ims or ImageJ TIFF at any pyramid level and crop
segment   automatic 3D instance segmentation, object table, model comparison
prompts   clicks to objects, propagation through Z, match to automatic objects
view      napari: volume, labels, prompt layers, the micro-sam annotator
export    labels as TIFF and .ims at the source position, tables as CSV
widgets   the notebook's panels

Runs in the ``micro-sam2`` conda env (micro_sam 2.0, PyTorch with CUDA).
"""
