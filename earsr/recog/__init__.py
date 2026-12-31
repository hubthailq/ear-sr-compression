"""Ear identification on real small images.

Real small images have no high-resolution ground truth, so PSNR cannot be computed. Identity labels exist: upscale the small image
with each method and compare its features with large images of the same subject. The recognition network is frozen and trained only on large images of
subjects outside the scoring group.
"""
