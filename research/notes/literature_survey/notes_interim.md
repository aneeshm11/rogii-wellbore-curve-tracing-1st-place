# agentB interim notes (literature survey) — scratch, not a deliverable

## Verified so far (source read directly)
- VeerNet (arXiv 2210.05597 / J. Imaging 9(7):136): UNet-ish conv encoder (1/32) + 2 transformer layers + 5 decoder blocks; multi-class
  mutually exclusive classes = curve slots (1..3 curves in a single cropped track), synthetic (15k 2-curve + 20k 3-curve images) + ~1000 LAS
  rendered; "synthetic curves ... random overlapping and wrapping factors"; best loss Lovasz; F1 0.35 / IoU 0.30; Pearson 0.62 on GR.
  post-proc = "extract 1D signal from mask" (not described). Code said public; URL not found. => weak; nothing to reuse.
- Drilling Info/Enverus patent US9911210 ("Logwire"): image-guided least-cost path between user control points; cost c = 1-(p+q)/2;
  anisotropic; structure-tensor orientation alignment; colour similarity; domain treated as "surface of a vertical cylinder ... vertical
  track edges connected" to follow wraps; then unwrapped; extracted curve removed from the image before tracing the next.
  US11340380: replicate track side by side to unwrap.
- Schlumberger US20240212384 (tracks/headers/plots segmentation, 2-stage, tiling w/ shifted boundaries ensemble, OCR depth);
  US12400466 (denoising model removes grid etc. -> extraction model; header gives line style/scale to tell curves apart).
- LineFormer (arXiv 2305.01837, ICDAR'23): Mask2Former + Swin-T, 100 queries, cls w=1, mask w=5 (dice+CE). GT masks = Bresenham,
  3 px thick, per line, overlapping pixels allowed. Decode: x-range from mask; per sampled column (interval 10) vertical runs
  (gap>2 splits), keep only columns with exactly 1 run, take run midpoint; linear interp. score_thr 0.3; no NMS; duplicates are a
  known failure ("5 masks for 4 lines"), fix = top-n by legend or IoU suppression. Repo TheJaeLal/LineFormer (mmdet, ckpt on GDrive,
  licence not shown in README).
- Kato et al. WACV'22 LP: seg net -> 4 line-style prob maps; nodes = up to 2*n_line sampled high-prob pixels per sampled column
  (d=3 px); binary var b(x_i,y,y',l,z,z') (per line l, occlusion flags); cost = colour + style + foreground + smoothness + occlusion;
  constraints: conservation, each NON-occluded node used by <=1 line (occluded slot can be shared), n_line paths. n_line from 85th
  percentile of per-column run count. PuLP/CBC; 0.2 s / 0.9 s / 9.6 s / 285 s for 1/2/4/8 lines.
- Plot2Spectra (arXiv 2107.02827): semantic seg + "optical flow" (slope field) tracing with smoothness+intensity+semantic terms;
  reports LaneNet / SpatialEmbedding pixel-embedding methods fail (one line gets several ids) on plots.
- CondLaneNet (arXiv 2105.05003; Apache-2.0; mmdet 2.0): proposal heatmap of start points + dynamic kernel params; per-instance
  row-wise location map (softmax per row, expectation) + offset map + per-row vertical range; RIM (LSTM) emits several kernels
  per proposal point for fork/dense lines. 800x320 input, shape head stride 4/8.
- UFLD (arXiv 2004.11757): per lane slot x row anchor classification over w cells (+1 no-lane); expectation decode; sim + shape loss.
- ECG Kaggle 2025 5th (dangnh0611, MIT): column-wise 1D Gaussian heatmap target per lead, JSD/CE column-wise loss >> BCE
  (22.90/22.88 vs 22.72), sigma 1.5-2 px best, resolution biggest gain (512->1024: 22.90->23.57), wide hi-res decoder, CoaT-lite-medium.
  4th (uchiyama33): direct regression (vertical GAP + 1D conv), SNR loss, aux segmentation, FCMAE pretraining on ECG images, median ens.
- Layering (Chen, Wu, Merhof, arXiv 2210.03551, BMVC'22; code looooongChen/instSeg): N layer channels; layering loss (attract/repel/
  sparse) -> adjacent objects in different layers; 2nd phase trains overlap areas multi-hot; instances = connected comps per layer.
  Evaluated on C. elegans (thin, overlapping).
- Skeleton Recall loss (arXiv 2404.03010, ECCV'24, MIC-DKFZ/Skeleton-Recall): tubed skeleton precomputed on CPU; soft recall on it.
- mBEST (arXiv 2302.09444, RA-L'23, StructuresComp/mBEST): mask -> skeleton -> traverse choosing pairing with minimal bending energy.
- Sat2Graph (arXiv 2007.09547): graph-tensor encoding; handles stacked roads (overpasses).

## Derived (mine, not literature)
- Adding a predicted curve always adds 0.5 to the PQ denominator (matched: +1 pair -0.5 missed; unmatched: +0.5 spurious).
  => emit iff p_match * F > S_window / 2  (about p > 0.5-0.55 at S=0.9, F=0.9); j-th duplicate of a bundle iff P(mult >= j)*F > S/2.
- windows of the metric (1600 rows, aligned) can be the inference unit => set prediction per window, no stitching identity needed.
