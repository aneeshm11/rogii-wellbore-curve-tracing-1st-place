# Literature and code review: tracing curves on scanned well logs

Survey of 2026-12-04 (agentB). Raw extracts and downloaded papers: `/workspace/scratch/agentB/`.

How far each source was checked: **[read]** raw text read by me (PDF converted to text, or a local file);
**[fetch]** the whole page or file went through the page-fetch tool, which returns answers and quotes written by a
small model, so I did not see the raw text; **[abs]** abstract or search-result summary only; **[mem]** written from
memory, only title and identifier checked. All arXiv identifiers were checked against the arXiv API; all other
links answered (MDPI refuses scripts). Fit statements are my judgement unless a source is quoted. Nothing was run.

## 1. The yardstick used for every method

1. **Curves are functions.** Annotated vertices sit on integer rows and y never decreases, so "one x per row plus a
   present/absent flag per row" reproduces an annotated curve exactly. The segment between two consecutive rows is
   the horizontal travel of a spike, and a wrap-around is a jump of one track width between two rows.
2. **The metric is a Dice over curves.** From `metric.py`, per 1,600-row window:
   S = sum F / (pairs + 0.5 missed + 0.5 spurious) = 2 * sum F / (n_annotated + n_predicted).
   Every emitted curve adds exactly 0.5 to the denominator, matched or not. So emit a candidate only if
   **p * F > S / 2** (p = probability that it gets a pair, F = its expected F-score when paired, S = the window
   score without it; other pairs assumed unchanged). At S = 0.9 and F = 0.9 this is p > 0.5. The same rule
   decides the j-th copy of a bundle.
3. **Your oracles on batch 12** (`work/logs/e02_oracle.log`, `e03_roundtrip.log`): the annotation without duplicate
   curves scores 0.939 (duplicates at F >= 0.5; 0.972 at F >= 0.8); 36 % of annotated curve-windows have such a
   partner; 23 % of windows hold 10-11 curves; without joins longer than 50 px the score is 0.919; bridging gaps
   costs 2 points; a 3 px shift is free, 5 px vertically gives 0.58; one x-interval per row keeps 0.9998.
4. **What a method therefore needs:** (a) several curves on the same pixels, (b) the right count, (c) joins across
   wraps and breaks at gaps, (d) geometry within about 3 px, (e) a decision on which visible curves to emit.

## 2. Short answer

- Four neighbouring fields reached the same conclusion: when curve-like objects touch or coincide, give every
  instance its own output map and do not group pixels. Line charts: LineFormer replaced keypoint grouping and
  flow tracing. Lanes: per-instance row-wise heads replaced pixel embeddings. ECG: the Kaggle solutions I could read
  (4th, 5th) predict one function per lead. Cells: pixel grouping is "inherently incapable of handling overlapping
  objects" (Chen et al., section 7).
- The model in `work/lib` (queries, one mask per curve, per-row interval decode on metric windows) is already this
  design. The useful output of the survey is section 8 (six changes to it, each with a source) and section 9.
- **Most useful single idea:** make each query's output a row-wise function (a softmax over x in every row, plus a
  present flag per row) and train it with a row-wise loss, as CondLaneNet and the ECG solutions do. Every row
  becomes one balanced classification, a mask cannot leak onto a neighbouring curve, and a wrap is a free jump.
- The well-log literature itself offers no edge. I found no write-up of this competition outside Kaggle.

## 3. Well-log digitisation

**VeerNet** — [arXiv 2210.05597](https://arxiv.org/abs/2210.05597), [J. Imaging 2023](https://www.mdpi.com/2313-433X/9/7/136); code said to be public, none found. [read]
- Idea: conv encoder to 1/32, two transformer layers, five decoder blocks. Output is one mutually exclusive class
  per curve slot (1-3 curves) on a crop of a single track. Trained on 35k synthetic images plus renderings of
  about 1,000 LAS files. Mask to signal: not described. Reported F1 0.35, IoU 0.30, Pearson 0.62 on gamma ray.
- Fit: none (fixed slots, one track, no crossing, bundle or wrap handling). Reusable: rendering synthetic logs from
  LAS data with random overlap and wrapping, which gives perfect instance labels.

**Enverus "Logwire" patents** — [US9911210](https://patents.google.com/patent/US9911210), [US11340380](https://patents.google.com/patent/US11340380). [fetch]
- Idea: semi-automatic. Least-cost path between user control points; the cost of a step is 1 minus the mean ink of
  its two pixels, optionally anisotropic, aligned with structure-tensor orientation, penalising colour change.
- Wraps: "the computation domain should be treated as the surface of a vertical cylinder". A traced curve can be
  erased before the next one is traced. The later patent unwraps by placing copies of the track side by side.
- Fit: cylinder topology and "trace, erase, repeat" carry over (design 5); control points must become learned
  starts and stops. Cost: low.

**SLB patents** — [US20240212384A1](https://patents.google.com/patent/US20240212384A1/en), [US12400466B2](https://patents.google.com/patent/US12400466B2/en). [fetch, pages truncated]
Pipelines only: segmentation of tracks, headers and plots on shifted tiles, OCR of depth labels, a denoising model
before a pixel-wise curve extractor, the header legend to tell curves apart. No method for crossings, bundles or
wraps; headers are blanked here. Open code: [ras2las](https://github.com/fr1ll/ras2las) (MIT), a stopped project plan.

## 4. Line-chart data extraction

**LineFormer** — [arXiv 2305.01837](https://arxiv.org/abs/2305.01837) (ICDAR 2023); [code](https://github.com/TheJaeLal/LineFormer):
mmdetection, no licence file, checkpoint on Google Drive. [read: paper, `infer.py`, `line_utils.py`; fetch: config]
- Model: Mask2Former, Swin-T, 100 queries, one class. Target per line is the polyline drawn 3 px thick. Masks of
  different lines may share pixels ("designed to allow multiple labels for the same pixels to address overlapping
  lines"). Loss weights: class 1, mask 5, dice 5, on 12,544 sampled points. Input 512 x 512, mask features stride 4.
- Mask to series: keep queries with score > 0.3; take the x-range of the mask; in every 10th column split the
  foreground into vertical runs (a gap > 2 px starts a new run); keep the column only if it has exactly one run and
  take the run midpoint; interpolate linearly. No duplicate suppression in the code.
- Crossings and occlusions are left to the network (the mask of a hidden line is trained to continue underneath).
  Reported weakness: duplicate masks for one line (5 for 4 lines); cure: top-n from the legend or IoU suppression.
- Fit: right mechanism for needs (a), (b), (e). Wrong details here: the decode drops columns with two runs and
  takes midpoints, which cuts spike tips; IoU suppression would delete the duplicates this metric requires.
  Cost: medium if started from mmdetection (Apache-2.0) or Hugging Face; already built in `work/lib`.

**Kato et al., "Parsing line chart images using linear programming"** — [WACV 2022](https://openaccess.thecvf.com/content/WACV2022/html/Kato_Parsing_Line_Chart_Images_Using_Linear_Programming_WACV_2022_paper.html); no code found. [read]
- Idea: a network gives probability maps for four line styles. Nodes are sampled ink pixels in every 3rd column. All
  lines are traced together as a min-cost flow solved as a linear program. Edge cost = colour consistency + style
  consistency + foreground + smoothness + occlusion penalty, measured against one colour/style centroid per line.
- Each node has a visible slot (at most one line) and an occluded slot that lines may share. This is how several
  lines pass through one pixel. Number of lines = 85th percentile of the per-column run count.
- Fit: closest classical formulation (functions, simultaneous tracing, shared nodes, dashed styles). Not usable as
  is: run time 0.2 / 0.9 / 9.6 / 285 s for 1 / 2 / 4 / 8 lines, the run-count estimate fails in bundles, colour
  centroids fail on 1-bit scans. Reusable: shared-node slots and per-curve appearance centroids (design 3).

**Others**
- Keypoint methods: ChartOCR ([WACV 2021](https://openaccess.thecvf.com/content/WACV2021/papers/Luo_ChartOCR_Data_Extraction_From_Charts_Images_via_a_Deep_Hybrid_WACV_2021_paper.pdf);
  [DeepRule](https://github.com/soap117/DeepRule), BSD-3, README does not name the paper) [read]: pivots of the
  line, push-pull embeddings, union-find; a point shared by two lines is an outlier and a small network classifies
  whether two points lie on one line. LineEX ([WACV 2023](https://openaccess.thecvf.com/content/WACV2023/html/P._LineEX_Data_Extraction_From_Scientific_Line_Charts_WACV_2023_paper.html);
  [code](https://github.com/Shiva-sankaran/LineEX), Apache-2.0) [read]: 64 keypoint queries grouped by legend
  markers. ChartDETR ([arXiv 2308.07743](https://arxiv.org/abs/2308.07743)) [fetch]: 14 keypoints per line. None
  fits: hundreds of vertices per curve and window, no legend, and LineFormer documents their failure at crossings.
- FigureSeer ([project](https://prior.allenai.org/projects/figureseer), ECCV 2016) [abs]: one dynamic-programming
  trace per legend entry. Plot2Spectra ([arXiv 2107.02827](https://arxiv.org/abs/2107.02827)) [read]: semantic mask,
  then a predicted slope field is followed from a start point. It reports that pixel-embedding methods (LaneNet,
  SpatialEmbedding) "fail to distinguish pixels from different plot lines especially when the number of lines
  increases and the distance between adjacent lines decreases".
- Benetech - Making Graphs Accessible (Kaggle 2023) [fetch of a secondary [summary](https://zenn.dev/yume_neko/articles/f31c3118e926ce)]: top teams read values with
  image-to-text models ([MatCha](https://arxiv.org/abs/2212.09662), [DePlot](https://arxiv.org/abs/2212.10505)); only 7th place segmented lines. Nothing transfers at 4 px.

## 5. ECG digitisation (the closest solved problem: function curves over a printed grid)

- **PhysioNet 2024 winner, ECG-Digitiser** ([arXiv 2410.14185](https://arxiv.org/abs/2410.14185); [code](https://github.com/felixkrones/ECG-Digitiser), BSD-2) [fetch]:
  Hough rotation, nnU-Net masks, signal = mean row of the mask pixels in each column. The authors note it "sometimes
  did not capture the peaks of the signals": the spike-tip loss of any mask-midpoint decode.
- **Kaggle "PhysioNet - Digitization of ECG Images" (2025-26), 5th place**
  ([code](https://github.com/dangnh0611/kaggle_ecg_digitization), MIT) [read: ablation; fetch: README]: rectify, crop per
  lead, U-Net predicts a column-wise 1-D Gaussian heatmap. Ablation on one fold (SNR): column-wise JS-divergence
  22.90, column-wise cross-entropy 22.88, per-pixel BCE 22.72; Gaussian sigma 1.5-2 px best (22.92 / 22.87, against
  22.65 at 4 px); input 512 -> 1024 px gives 22.90 -> 23.57, the largest single gain; wider decoder channels at high
  resolution give 22.66 -> 23.16.
- **4th place** ([code](https://github.com/uchiyama33/physionet_4th_place), no licence) [read: solution.md]: direct
  regression (vertical pooling, then 1-D convolution) with a loss equal to the metric, segmentation only as an
  auxiliary task, masked-autoencoder pretraining on ECG images, median instead of mean ensembling. Synthetic
  images in these contests come from [ecg-image-kit](https://github.com/alphanumericslab/ecg-image-kit) (BSD-3).
- Fit: direct evidence, modest in size (0.18 dB), that a per-row distribution loss beats per-pixel BCE on the same
  target, and that resolution matters more than anything else. Not usable as is: ECG has fixed lead slots and a
  known layout; here the slots must be queries. The 1st-3rd place write-ups could not be read.

## 6. Per-instance prediction: set and query based models, lane detection, polylines

**Mask2Former** ([arXiv 2112.01527](https://arxiv.org/abs/2112.01527); [code](https://github.com/facebookresearch/Mask2Former), MIT; COCO weights on
[Hugging Face](https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance), licence "other") [mem; LineFormer config]: each query gives a class score and a
mask (query embedding times a stride-4 pixel embedding); masked attention; Hungarian set loss on sampled points.
It is box-free, so a curve spanning the window is a normal object.
**Mask DINO** ([arXiv 2206.02777](https://arxiv.org/abs/2206.02777); Apache-2.0) [mem]: built on box queries and
box-anchored attention; the box of a curve is its whole track, so I expect no gain (untested). **EoMT**
([arXiv 2503.19108](https://arxiv.org/abs/2503.19108); [code](https://github.com/tue-mps/eomt), MIT) [fetch: README]:
plain ViT with query tokens and DINOv2/v3 weights; 14-16 px patches make 1-3 px curves hard. Low priority.

**CondLaneNet** — [arXiv 2105.05003](https://arxiv.org/abs/2105.05003); [code](https://github.com/aliyun/conditional-lane-detection), Apache-2.0, mmdetection 2.0, lane weights only. [read]
- Idea: a proposal head finds the start point of each lane and emits the parameters of a dynamic convolution. Each
  instance then gets its own row-wise location map (softmax over x in every row, expected x), an offset map, and a
  per-row present/absent classification. A recurrent module emits several kernels from one start point for fork
  and dense lines ("the overlapping lines can be distinguished").
- Fit: the best structural match in the literature. A function by construction; own map per instance (bundles);
  present flag per row (gaps); a wrap is a jump of the row-wise maximum and needs no painted join.
- Not usable as is: 800 x 320 inputs, smooth-lane assumptions, start points at the image bottom. Cost: high as a
  whole model (custom heads, no useful weights); low as an extra loss on the current masks (section 8, change 1).
- **CondLSTR** ([ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Chen_Generating_Dynamic_Kernels_via_Transformers_for_Lane_Detection_ICCV_2023_paper.pdf);
  code not located) [abs]: same heads, kernels generated by transformer queries: Mask2Former with row-wise heads.

**Other lane detectors, polyline and tracking transformers**
- UFLD ([arXiv 2004.11757](https://arxiv.org/abs/2004.11757); [code](https://github.com/cfzd/Ultra-Fast-Lane-Detection),
  MIT) [fetch]; E2E-LMD ([arXiv 2005.08630](https://arxiv.org/abs/2005.08630)) [mem]: per lane slot and row, classify
  among w cells plus "absent"; decode by expectation (95.87 against 95.77 for argmax). Slots are fixed by position,
  so curves cannot cross. Reusable: expectation decode, the absent class.
- CLRNet ([arXiv 2203.10350](https://arxiv.org/abs/2203.10350); [code](https://github.com/Turoad/CLRNet), Apache-2.0)
  [read]; LaneATT ([arXiv 2010.12035](https://arxiv.org/abs/2010.12035), MIT), LSTR
  ([arXiv 2011.04233](https://arxiv.org/abs/2011.04233), BSD-3) [mem]: straight anchors refined to 72 points, or
  polynomials, with suppression of overlapping lanes. Not fit for wiggly, crossing, coincident curves. Reusable:
  CLRNet's Line-IoU loss (each row point widened to a segment of radius e; intersections over unions summed over
  rows) is a ready differentiable stand-in for the metric's F with e = 4. CLRerNet
  ([arXiv 2305.08366](https://arxiv.org/abs/2305.08366)) [abs]: for a row-based detector "correct lane positions
  are already among the predictions" and confidence that represents IoU with the ground truth is "the most
  beneficial". Same lesson as the emission rule of section 1.
- LaneAF ([arXiv 2103.12040](https://arxiv.org/abs/2103.12040); [code](https://github.com/sel118/LaneAF), no licence)
  [fetch]: per-pixel unit vectors to the lane centre in the same and in the previous row, decoded row by row; one
  vector per pixel, so identity is lost where curves merge. RCLane ([arXiv 2207.09399](https://arxiv.org/abs/2207.09399))
  [abs]: per pixel the direction and distance to the next point on the lane. Useful only as extra dense heads.
- MapTR ([arXiv 2208.14437](https://arxiv.org/abs/2208.14437); MIT): 20 points per polyline. PolyFormer ([arXiv 2302.07387](https://arxiv.org/abs/2302.07387);
  Apache-2.0): vertices generated one by one. [mem] Not fit: hundreds of vertices per curve and window.
- MOTR ([arXiv 2105.03247](https://arxiv.org/abs/2105.03247)), TrackFormer ([arXiv 2101.02702](https://arxiv.org/abs/2101.02702))
  [mem], GTR ([arXiv 2203.13250](https://arxiv.org/abs/2203.13250)) [abs]: queries that keep identity across frames.
  With rows as frames this gives identity along the well, which matching does not need but selection does.

**Known weakness of one-to-one matching on heavily overlapping objects** [abs]
- "DETR for crowd pedestrian detection" ([arXiv 2012.06785](https://arxiv.org/abs/2012.06785)): DETR falls behind
  Faster R-CNN in crowds; "the bipartite match ... harms the training". "Progressive end-to-end object detection in
  crowded scenes" ([arXiv 2203.07669](https://arxiv.org/abs/2203.07669)): "multiple predictions ... for a single
  object, typically in crowded scenes"; cure: accept confident queries first, refine the rest conditioned on them.
  CrowdDet ([arXiv 2003.09163](https://arxiv.org/abs/2003.09163)): "let each proposal predict a set of correlated
  instances rather than a single one".
- Training aids: DN-DETR ([arXiv 2203.01305](https://arxiv.org/abs/2203.01305): slow convergence "results
  from the instability of bipartite graph matching"; adds queries built from noised ground truth), H-DETR
  ([arXiv 2207.13080](https://arxiv.org/abs/2207.13080)) and Group DETR ([arXiv 2207.13085](https://arxiv.org/abs/2207.13085))
  (extra one-to-many branches), DINO ([arXiv 2203.03605](https://arxiv.org/abs/2203.03605): queries selected from
  encoder features).

## 7. Thin structures, tracing through crossings, overlap, selection

**Losses and targets for a dense stage**
- clDice ([arXiv 2003.07311](https://arxiv.org/abs/2003.07311); MIT) [mem]: soft skeletons by repeated min/max
  pooling; heavy on the GPU. Skeleton Recall ([arXiv 2404.03010](https://arxiv.org/abs/2404.03010);
  [code](https://github.com/MIC-DKFZ/Skeleton-Recall), Apache-2.0) [abs]: recall on a precomputed tubed skeleton;
  cheap. cbDice ([arXiv 2407.01517](https://arxiv.org/abs/2407.01517); Apache-2.0) [mem]. Fit: the annotation already is
  the centreline, so a recall term on a 2-3 px tube is nearly free and targets broken curves (pieces under 50 px
  are dropped). The organisers state that pixel accuracy is not where the score is lost, so expect a small gain.
- Gaussian or distance-to-centreline regression ([Deep Watershed](https://arxiv.org/abs/1611.08303) [mem]; the ECG
  sigma result) gives a sub-pixel ridge to snap to. Optional, for dashed lines: message passing or snake-shaped
  kernels along the structure ([SCNN](https://arxiv.org/abs/1712.06080), [RESA](https://arxiv.org/abs/2008.13719),
  [DSCNet](https://arxiv.org/abs/2307.08388), MIT) [mem].

**Representations that survive a crossing**
- Sat2Graph ([arXiv 2007.09547](https://arxiv.org/abs/2007.09547); [code](https://github.com/songtaohe/Sat2Graph),
  MIT) [fetch]: 19 channels per pixel: vertex probability and, for six 60-degree sectors, edge probability and
  offset to the next vertex. Roads that cross without a junction stay separate (overpasses: precision 83 %,
  recall 50 %). Orientation lifting: Bekkers et al. ([arXiv 1212.3530](https://arxiv.org/abs/1212.3530)) track
  vessels in position-orientation space [mem]; Liu et al., "Intersection to Overpass" (CVPRW 2019), predict six
  orientation-specific masks and pair segment ends [abs, paper not reachable]; PolyVector fields
  ([arXiv 1801.01922](https://arxiv.org/abs/1801.01922)) store two directions per pixel [abs].
- Fit: separates curves that cross at different slopes. Does nothing for bundles, where curves run parallel.

**Tracing agents and learned grouping**
- RoadTracer ([arXiv 1802.03680](https://arxiv.org/abs/1802.03680), MIT), RNGDet++ ([arXiv 2209.10150](https://arxiv.org/abs/2209.10150),
  GPL-3.0), Flood-Filling Networks ([arXiv 1611.00421](https://arxiv.org/abs/1611.00421)), CNN orientation tracker
  ([arXiv 1810.03143](https://arxiv.org/abs/1810.03143)) [mem]: one structure is followed step by step with a
  network in the loop. Identity through crossings by construction, but slow, and errors accumulate.
- SAM-Road ([arXiv 2403.16051](https://arxiv.org/abs/2403.16051); [code](https://github.com/htcr/sam_road), MIT)
  [abs]: dense masks, vertices by local maxima, a small transformer predicts whether two vertices are connected.
  TARDIS/DIST ([paper](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11702698/)) [abs]: skeleton points,
  pairwise connection probability, greedy cut into filaments. These are the templates for design 3.
- mBEST ([arXiv 2302.09444](https://arxiv.org/abs/2302.09444); GPL-3.0) [abs]: at each skeleton intersection pair
  the branches with minimal bending energy. FASTDLO ([code](https://github.com/lar-unibo/fastdlo), no licence)
  [fetch: README]: a similarity network scores branch pairs. A junction rule to re-implement, not to import.

**Global assignment with rows as frames**
- Min-cost-flow tracking [mem]: Pirsiavash et al. ([CVPR 2011](https://www.cs.cmu.edu/~deva/papers/track2011.pdf)), Berclaz et al.
  ([k shortest paths](https://infoscience.epfl.ch/handle/20.500.14299/65062)), [muSSP](https://github.com/yu-lab-vt/muSSP) (Apache-2.0, C++);
  [OR-Tools](https://github.com/google/or-tools) (Apache-2.0) is enough at this size.
- Merged detections [abs]: Conservation Tracking ([ICCV 2013](https://openaccess.thecvf.com/content_iccv_2013/html/Schiegg_Conservation_Tracking_2013_ICCV_paper.html)):
  a classifier predicts how many objects a detection contains and a global model conserves the count. Henriques et
  al. ([ICCV 2011](https://mlanthology.org/iccv/2011/henriques2011iccv-globally/)): a flow finds the groups,
  identities are assigned across groups afterwards. This is the bundle problem.
- Mutex Watershed ([arXiv 1904.12654](https://arxiv.org/abs/1904.12654)) [mem]: partition with attract and
  cannot-link edges (here: two chains present in the same row are different curves). A partition cannot put one
  chain in two curves, so it does not cover bundles.
- Fit: exact for functions (paths are monotone in y). Bundles through node capacity = predicted multiplicity,
  wraps through edges between the two track borders. Limit: costs are pairwise, so identity after a crossing or a
  bundle needs an appearance term per curve or a repair step where strands leave the shared stretch. Cost: low for
  the solver, medium for the edge costs and the repair step.

**Instance embeddings and overlap**
- Discriminative loss ([arXiv 1708.02551](https://arxiv.org/abs/1708.02551)), spatial embeddings
  ([arXiv 1906.11109](https://arxiv.org/abs/1906.11109)), associative embedding ([arXiv 1611.05424](https://arxiv.org/abs/1611.05424)) [mem]:
  one vector per pixel, clusters are instances, so a pixel shared by two curves holds one vector. With 36 % of
  curve-windows in near-coincident pairs this is a structural ceiling of the 0.60 notebook, not a tuning problem.
  Keep embeddings as appearance features for linking, trained to be constant along a well.
- Outputs that allow two instances on one pixel: one mask per query (Mask2Former,
  [SOLOv2](https://arxiv.org/abs/2003.10152), [CondInst](https://arxiv.org/abs/2003.05664) [mem]), one row-wise map
  per instance (CondLaneNet), one channel per slot (ECG), flows with shared nodes (Kato), and layering.
- **Layering** (Chen, Wu, Merhof; [arXiv 2210.03551](https://arxiv.org/abs/2210.03551);
  [code](https://github.com/looooongChen/instSeg), GPL-3.0) [read]: N output channels; a loss pulls each object into
  one channel and pushes touching objects into different channels; a second phase trains overlap areas to be active
  in several channels; instances are connected components per channel. Tested on C. elegans (thin, overlapping).
  Here it needs N >= 12 and a channel assignment that stays consistent between tiles. MultiStar
  ([arXiv 2011.13228](https://arxiv.org/abs/2011.13228)) and BCNet ([arXiv 2103.12340](https://arxiv.org/abs/2103.12340))
  [abs] handle overlap for blobs or for two layers only: not fit.

**Which curves the annotators chose**
- Sparsely annotated detection (SparseDet [arXiv 2201.04620](https://arxiv.org/abs/2201.04620), Co-mining
  [2012.01950](https://arxiv.org/abs/2012.01950), background recalibration [2002.05274](https://arxiv.org/abs/2002.05274),
  soft sampling [1806.06986](https://arxiv.org/abs/1806.06986)) and positive-unlabelled detection
  ([2002.04672](https://arxiv.org/abs/2002.04672)) [abs] treat unlabelled objects as possible positives. That is right
  outside the zone (the ignore label already does it) and wrong inside: there an unannotated curve counts as
  spurious, so the annotator's choice is part of the target.
- I found no paper on predicting which objects an annotator chose to trace. Working equivalents: the "no object"
  class of a set loss, a second-stage classifier on curve-level features trained on "did this predicted curve get a
  pair", and a confidence trained to equal match quality (CLRerNet; [VarifocalNet](https://arxiv.org/abs/2008.13367)).

## 8. Six changes to the current query model, each with its source

1. **Add a row-wise loss.** For each matched query and each row where its curve is present, take a softmax of the
   query's logits across the row and apply cross-entropy against the annotated interval, or use two maps (left end
   and right end, one position per row each), plus a present/absent logit per row. Sources: ECG ablation (row-wise
   distribution loss above per-pixel BCE), CondLaneNet, UFLD. Why here: every row is a balanced classification, a
   mask cannot leak onto a second curve in the same row, a wrap needs no painted join, a gap is the flag.
2. **Train the score to equal match quality, then apply p * F > S / 2.** Target of a matched query = its soft F
   (Line-IoU with radius 4 px). Sources: CLRerNet, VarifocalNet. Use the same rule for the j-th copy in a bundle.
3. **Stabilise matching in bundles.** Queries built from noised annotated curves (DN-DETR, Mask DINO), an extra
   one-to-many branch (H-DETR; ChartDETR uses 3 copies), or progressive acceptance (arXiv 2203.07669).
4. **Give exactly coincident curves a multiplicity.** 11.6 % of windows hold curve pairs with F >= 0.95. Merge them
   into one target with a count class and emit k copies (CrowdDet; count classifier of Conservation Tracking).
   Cross-check with a dense "curves through this pixel" head: never emit more curves along a path than it counts.
5. **Conserve the count along depth.** A bundle that is coincident for a whole window cannot be counted from that
   window. The number of curves crossing a window border is the same on both sides, so propagate counts from
   windows where the curves separate (Conservation Tracking; a second pass, or a count prior as an input channel).
6. **Anchor queries to evidence and decide selection once per curve.** Queries from peaks of the semantic head on a
   few rows of the window (CondLaneNet start points, DINO query selection). An annotator presumably chooses a curve
   for the whole well (check in the annotation); if so, link windows by appearance, pool the selection score over
   the curve, then apply rule 2.

Decode rules that follow from section 1: join consecutive present rows however far apart in x; visit both ends of a
row interval in the order of travel, never the midpoint; no suppression between curves. Two cheap oracles would size
changes 4 and 5: the annotation with duplicates removed at F >= 0.95, and each bundle replaced by k copies of its mean.

## 9. Ranked designs for this problem (costs are my estimates for one person with the current code base)

| # | Design | Cost | Main risk |
|---|--------|------|-----------|
| 1 | **Set prediction per metric window with one output per curve** (the current model) plus the changes of section 8. Sources: LineFormer, CondLaneNet/CondLSTR, ECG. | Model exists; changes 1, 2, 4 a few days | One-to-one matching among near-identical curves gives wrong counts in the 23 % of windows with 10-11 curves (crowd papers, section 6); training time left before the deadline. |
| 2 | **Conditional single-curve decoder** (CondLaneNet style): seeds on a few rows of a dense ridge map; each seed gives a dynamic kernel and one row-wise function; curves from different seeds with F > 0.95 are merged; multiplicity from the count head. No Hungarian matching, so it is the fallback if design 1 does not converge. | About a week; reuses backbone and decode | A seed inside a tight bundle is ambiguous; telling "same curve found twice" from "true duplicate" rests on the count head. |
| 3 | **Dense network, chain graph, global assignment**: centreline, appearance embedding, multiplicity and slope heads; runs linked into chains; min-cost flow with node capacity = multiplicity and wrap edges (Kato, Conservation Tracking), or a small transformer that assigns chains to curves (SAM-Road, DIST, GTR); identity repair where strands leave a bundle; curve-level classifier. | 1-2 weeks, mostly tuning | Braided bundles shatter into chains of a few pixels, leaving the association little to work with; many hand-set costs. Strong on the 53 % of windows with 1-3 curves. |
| 4 | **Slot outputs on the dense network**: layering with N >= 12 channels, or slope-binned channels (Sat2Graph, Intersection to Overpass), so a pixel can be active for several curves without queries. | About a week; no reusable code | Channel assignment must stay consistent between tiles; slope bins do not separate parallel curves; the layering loss is unproven on curves this long. |
| 5 | **Trace, erase, repeat on the cylinder** (Logwire, FigureSeer, Plot2Spectra): Viterbi path over rows on a learned cost (ridge, slope field, appearance centroid), wrap as a cylinder edge, stop by the quality score. | 2-3 days on top of a dense network | Greedy order: the first path steals segments of later curves; coincident curves need "do not erase" logic. Simple and controllable; a per-window fallback. |

## 10. Not verified

- Kaggle ECG 1st-3rd place write-ups and all Kaggle discussion pages (not readable by the fetcher).
- Code locations for VeerNet and CondLSTR. Whether DeepRule is the ChartOCR code (its README does not say).
- "Intersection to Overpass", TARDIS/DIST and Henriques et al.: known from search-result summaries only.
- **[fetch]** items: details and quotes are as the fetch tool returned them (UFLD, LaneAF, Sat2Graph, ChartDETR,
  ECG-Digitiser, LineFormer config, patents). Check the source before relying on a single number or quote.
- All **[mem]** items. All fit judgements, costs and the gains expected from section 8: none was tested on this data.
- What the leaders at 0.90 use: nothing public.
