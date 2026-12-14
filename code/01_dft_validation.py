"""Step 1: validate your DFT matrix (YOUR script: the brief says validation and
interpretation must be your own, so this one is left for you to write).

Suggested contents (brief, steps 1a-1d):
  - common.spike_signal() as the test vector
  - F = mine.dft_matrix(128); compare F @ s with common.fft1c(s)
    in magnitude AND phase, and report the max abs error
  - recover s with np.linalg.inv(F) and compare with the ground truth
  - save your figure(s) into ../report/figs/
"""
