"""Set loss for CurveFormer: Hungarian matching of queries to annotated curves, zone-aware.

Only the evaluation zone carries supervision:
  * mask losses are computed on zone pixels only (outside it real curves exist but nobody annotated them);
  * an unmatched query is pushed to "no object" only if its mask lies (mostly) inside the zone - a curve predicted in
    a track where annotators did not work is neither right nor wrong.
Per matched pair: balanced BCE (positives averaged over the curve's pixels, negatives summed and divided by a multiple
of that count, so a false blob the size of the curve costs as much as missing it) + Dice + a row-wise term (in every
row where the curve exists the softmax over the row must sit on the annotated interval) + multiplicity cross-entropy
+ quality (the metric's F computed on masks) regression.
Coincident annotated curves (mask IoU >= dup_iou) are one target with a count.
Deep supervision: the last decoder output is supervised at the mask resolution, the earlier ones on max-pooled logits
and targets (`aux_pool`), which is the exact coarse version of the same problem at a quarter of the cost.
"""
import torch, torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def pair_costs(z, t, zm, neg_div=3.0, eps=1.0, zmax=None, td=None):
    """z: (N, P) logits, t: (M, P) {0,1} float (already restricted to the zone), zm: (P,) zone {0,1}.
    Returns bce (N, M) and dice (N, M).
    Tolerant form (zmax, td given): zmax = logits max-pooled over the tolerance neighbourhood, td = targets dilated by it.
    A target cell is satisfied by a positive anywhere in its neighbourhood, and positives inside the dilated target
    cost nothing - the mask-space version of the metric's distance tolerance."""
    npos = t.sum(1)                         # (M,)
    if zmax is None:
        sp_pos = F.softplus(-z) * zm        # cost of calling a positive pixel negative
        sp_neg = F.softplus(z) * zm
        prob = torch.sigmoid(z) * zm
        pos_term = (sp_pos @ t.T) / (npos[None] + eps)
        neg_term = (sp_neg.sum(1, keepdim=True) - sp_neg @ t.T) / (neg_div * npos[None] + 50.0)
        inter = prob @ t.T
        dice = 1.0 - (2.0 * inter + eps) / (prob.sum(1, keepdim=True) + npos[None] + eps)
        return pos_term + neg_term, dice
    sp_neg = F.softplus(z) * zm
    prob = torch.sigmoid(z) * zm
    pos_term = (F.softplus(-zmax) @ t.T) / (npos[None] + eps)
    neg_term = (sp_neg.sum(1, keepdim=True) - sp_neg @ td.T) / (neg_div * npos[None] + 50.0)
    rec = (torch.sigmoid(zmax) @ t.T) / (npos[None] + eps)
    prec = (prob @ td.T + eps) / (prob.sum(1, keepdim=True) + eps)
    dice = 1.0 - 2.0 * prec * rec / (prec + rec).clamp(min=1e-6)
    return pos_term + neg_term, dice


def group_coincident(t, thr=0.85):
    """t: (M, P) {0,1}. Curves whose masks coincide (IoU >= thr) form one target: returns (representatives, counts)."""
    M = t.shape[0]
    if M <= 1:
        return list(range(M)), [1] * M
    inter = t @ t.T
    area = t.sum(1)
    iou = (inter / (area[:, None] + area[None, :] - inter).clamp(min=1.0)).cpu().numpy()
    owner = [-1] * M; reps = []; cnt = []
    for i in range(M):
        if owner[i] >= 0:
            continue
        g = len(reps); reps.append(i); cnt.append(0)
        for j in range(i, M):
            if owner[j] < 0 and iou[i, j] >= thr:
                owner[j] = g; cnt[g] += 1
    return reps, cnt


def group_tolerant(g, thr=0.95, tol=2):
    """g: (M, h, w) {0,1}. Curves that the metric cannot tell apart (each lies within `tol` cells of the other for at
    least `thr` of its length, i.e. tolerant F >= thr) become one target = the union of their masks, with a count.
    Returns (targets (G, h, w), counts (G,) long, members: list of index lists)."""
    M = g.shape[0]
    if M <= 1:
        return g, torch.ones(M, dtype=torch.long, device=g.device), [[i] for i in range(M)]
    gd = F.max_pool2d(g[None], 2 * tol + 1, 1, tol)[0]
    area = g.flatten(1).sum(1).clamp(min=1.0)
    cov = (g.flatten(1) @ gd.flatten(1).T) / area[:, None]            # cov[i, j]: share of curve i within tol of curve j
    f = (2 * cov * cov.T / (cov + cov.T).clamp(min=1e-6)).cpu().numpy()
    owner = [-1] * M; members = []
    for i in range(M):
        if owner[i] >= 0:
            continue
        grp = [j for j in range(i, M) if owner[j] < 0 and f[i, j] >= thr]
        for j in grp:
            owner[j] = len(members)
        members.append(grp)
    tg = torch.stack([g[torch.as_tensor(m, device=g.device)].amax(0) for m in members])
    cnt = torch.as_tensor([len(m) for m in members], device=g.device)
    return tg, cnt, members


def _layer(z3, c, mlog, qlog, t3, zm2, mult_t, w, tol, want_stats, band=0):
    """One decoder output of one image. z3: (N, h, w) logits, t3: (M, h, w) {0,1} (inside the zone), zm2: (h, w).
    band > 0: tolerant mask losses with a don't-care band of `band` cells around every target."""
    dev = z3.device
    N, hh, ww = z3.shape
    z = z3.flatten(1); zm = zm2.flatten()
    M = t3.shape[0]
    target = torch.zeros(N, device=dev)
    weight = torch.full((N,), w["noobj"], device=dev)
    st = {}
    with torch.no_grad():
        pm = (z > 0).float()
        tot = pm.sum(1); ins = (pm * zm[None]).sum(1)
        weight[(tot > 20) & (ins < 0.5 * tot)] = 0.0                 # mostly outside the zone: no opinion
    if M == 0:
        l_cls = (F.binary_cross_entropy_with_logits(c, target, reduction="none") * weight).sum()
        return z.sum() * 0.0 + w["cls"] * l_cls, (dict(cls=float(l_cls.detach())) if want_stats else {})
    t = t3.flatten(1)
    if band > 0:
        k = 2 * band + 1
        zmax3 = F.max_pool2d(z3[None], k, 1, band)[0]                 # (N, h, w) best logit within the band
        td3 = F.max_pool2d(t3[None], k, 1, band)[0] * zm2[None]       # (M, h, w) dilated targets
        zmax = zmax3.flatten(1); td = td3.flatten(1)
    with torch.no_grad():
        bce_c, dice_c = pair_costs(z, t, zm) if band <= 0 else pair_costs(z, t, zm, zmax=zmax, td=td)
        cost = w["bce"] * bce_c + w["dice"] * dice_c - w["cls"] * torch.sigmoid(c)[:, None]
        cost = torch.nan_to_num(cost, nan=1e4, posinf=1e4, neginf=-1e4)
        ri, ci = linear_sum_assignment(cost.cpu().numpy())
    ri = torch.as_tensor(ri, device=dev); ci = torch.as_tensor(ci, device=dev)
    zz = z[ri]; tt = t[ci]
    npos = tt.sum(1)
    pp = torch.sigmoid(zz) * zm[None]
    if band <= 0:
        l_bce = ((F.softplus(-zz) * tt).sum(1) / (npos + 1.0)
                 + (F.softplus(zz) * zm[None] * (1 - tt)).sum(1) / (3.0 * npos + 50.0))
        l_dice = 1.0 - (2.0 * (pp * tt).sum(1) + 1.0) / (pp.sum(1) + npos + 1.0)
        row_t = tt
    else:
        zzm = zmax[ri]; ttd = td[ci]
        l_bce = ((F.softplus(-zzm) * tt).sum(1) / (npos + 1.0)
                 + (F.softplus(zz) * zm[None] * (1 - ttd)).sum(1) / (3.0 * npos + 50.0))
        rec_s = (torch.sigmoid(zzm) * tt).sum(1) / (npos + 1.0)
        prec_s = ((pp * ttd).sum(1) + 1.0) / (pp.sum(1) + 1.0)
        l_dice = 1.0 - 2.0 * prec_s * rec_s / (prec_s + rec_s).clamp(min=1e-6)
        row_t = ttd
    lm = w["bce"] * l_bce.sum() + w["dice"] * l_dice.sum()
    zr = zz.view(-1, hh, ww); tr = tt.view(-1, hh, ww)
    if w["row"] > 0:
        zrm = zr.masked_fill(zm2[None] < 0.5, -1e4)
        present = tr.sum(-1) > 0
        rt = row_t.view(-1, hh, ww)
        l_row = ((torch.logsumexp(zrm, -1) - torch.logsumexp(zrm.masked_fill(rt < 0.5, -1e4), -1)) * present).sum(1) \
            / present.sum(1).clamp(min=1)
        lm = lm + w["row"] * l_row.sum()
    with torch.no_grad():                                            # the metric's F on masks (precision / recall within tol cells)
        pr = (zr > 0).float() * zm2[None]
        gd = F.max_pool2d(tr, 2 * tol + 1, 1, tol); pd_ = F.max_pool2d(pr, 2 * tol + 1, 1, tol)
        prec = (pr * gd).sum((1, 2)) / pr.sum((1, 2)).clamp(min=1.0)
        rec = (tr * pd_).sum((1, 2)) / tr.sum((1, 2)).clamp(min=1.0)
        f_tol = 2 * prec * rec / (prec + rec).clamp(min=1e-6)
    if w["mult"] > 0:
        ml = mlog[ri]
        mt_ = mult_t[ci].clamp(max=ml.shape[1]) - 1
        l_mult = F.cross_entropy(ml, mt_, reduction="sum")
        lm = lm + w["mult"] * l_mult
    if w["qual"] > 0:
        l_qual = F.binary_cross_entropy_with_logits(qlog[ri], f_tol, reduction="sum")
        lm = lm + w["qual"] * l_qual
    target[ri] = 1.0; weight[ri] = 1.0
    l_cls = (F.binary_cross_entropy_with_logits(c, target, reduction="none") * weight).sum()
    if want_stats:
        st = dict(cls=float(l_cls.detach()), bce=float(l_bce.detach().sum()), dice=float(l_dice.detach().sum()),
                  row=float(l_row.detach().sum()) if w["row"] > 0 else 0.0, mult=float(l_mult.detach()) if w["mult"] > 0 else 0.0,
                  qual=float(l_qual.detach()) if w["qual"] > 0 else 0.0, good=int((f_tol >= 0.5).sum()), f=float(f_tol.sum()),
                  mult_ok=int((ml.argmax(1) == mt_).sum()) if w["mult"] > 0 else 0)
    return lm + w["cls"] * l_cls, st


def mp_loss(mp_outs, tg, valid, zone, w_bce=2.0, w_dice=5.0, w_row=1.0, w_cls=2.0):
    """Mask-piloted queries: output k of image b has to reproduce target k (no matching). Same mask terms as a
    matched pair. mp_outs: list over decoder layers of (cls (B, K), masks (B, K, h, w)); tg: (B, K, h, w); valid: (B, K)."""
    dev = tg.device
    total = torch.zeros((), device=dev); n = int(valid.sum())
    if n == 0 or not mp_outs:
        return total
    for cls, masks in mp_outs:
        for b in range(tg.shape[0]):
            v = valid[b]
            if not bool(v.any()):
                continue
            zm2 = zone[b, 0].float(); zm = zm2.flatten()
            zz3 = masks[b][v].float(); tt3 = tg[b][v].float() * zm2[None]
            zz = zz3.flatten(1); tt = tt3.flatten(1); npos = tt.sum(1)
            pp = torch.sigmoid(zz) * zm[None]
            l_bce = (F.softplus(-zz) * tt).sum(1) / (npos + 1.0) + (F.softplus(zz) * zm[None] * (1 - tt)).sum(1) / (3.0 * npos + 50.0)
            l_dice = 1.0 - (2.0 * (pp * tt).sum(1) + 1.0) / (pp.sum(1) + npos + 1.0)
            l = w_bce * l_bce.sum() + w_dice * l_dice.sum()
            if w_row > 0:
                zrm = zz3.masked_fill(zm2[None] < 0.5, -1e4); present = tt3.sum(-1) > 0
                l_row = ((torch.logsumexp(zrm, -1) - torch.logsumexp(zrm.masked_fill(tt3 < 0.5, -1e4), -1)) * present).sum(1) / present.sum(1).clamp(min=1)
                l = l + w_row * l_row.sum()
            l = l + w_cls * F.binary_cross_entropy_with_logits(cls[b][v].float(), torch.ones(int(v.sum()), device=dev), reduction="sum")
            total = total + l
    return total / max(1, n)


def zone_loss(zlogit, zone):
    """zlogit: (B,1,h8,w8) logits; zone: (B,1,h,w) bool at the mask stride -> BCE against the zone area-pooled to the head's grid."""
    t = F.adaptive_avg_pool2d(zone.float(), zlogit.shape[-2:])
    return F.binary_cross_entropy_with_logits(zlogit.float(), t)


def end_loss(elogit, etarget, zone):
    """Balanced BCE + Dice for the curve end-point map, inside the zone only (ends are known only for annotated curves)."""
    z = elogit.float(); t = etarget.float() * zone.float(); zm = zone.float()
    npos = t.sum((1, 2, 3))
    bce = (F.softplus(-z) * t).sum((1, 2, 3)) / (npos + 1.0) + (F.softplus(z) * zm * (1 - t)).sum((1, 2, 3)) / (3.0 * npos + 500.0)
    p = torch.sigmoid(z) * zm
    dice = 1.0 - (2.0 * (p * t).sum((1, 2, 3)) + 1.0) / (p.sum((1, 2, 3)) + npos + 1.0)
    has = (npos > 0).float()
    return (bce + dice * has).mean()


def set_loss(outs, sem, gt, nk, zone, w_cls=2.0, w_bce=2.0, w_dice=5.0, w_noobj=0.5, w_sem=1.0, min_px=12, w_row=1.0,
             w_mult=1.0, dup_iou=0.85, w_qual=1.0, tol=2, aux_pool=1, dup_f=None, band=0):
    """outs: list of (cls (B,N), masks (B,N,h,w), mult (B,N,Mx), qual (B,N)); sem: (B,1,h,w); gt: (B,K,h,w) bool;
    nk: (B,); zone: (B,1,h,w) bool."""
    B = gt.shape[0]
    L = len(outs)
    dev = gt.device
    w = dict(cls=w_cls, bce=w_bce, dice=w_dice, noobj=w_noobj, row=w_row, mult=w_mult, qual=w_qual)
    stats = dict(loss_cls=0.0, loss_bce=0.0, loss_dice=0.0, loss_row=0.0, loss_mult=0.0, loss_qual=0.0, loss_sem=0.0, n_gt=0,
                 n_match_good=0, n_dup_targets=0, mult_ok=0, f_sum=0.0)
    total = torch.zeros((), device=dev)
    n_inst = 0
    per_layer = [torch.zeros((), device=dev) for _ in range(L)]
    for b in range(B):
        zm2 = zone[b, 0].float()                                         # (h, w)
        g = gt[b, : int(nk[b])].float() * zm2[None]                      # (M0, h, w), inside the zone
        keep = g.flatten(1).sum(1) >= min_px                             # curves with too little inside the zone are dropped
        g = g[keep]
        union = (g.sum(0) > 0).float()                                   # semantic (union) target inside the zone
        if dup_f and g.shape[0] > 1:                                     # curves the metric cannot tell apart -> one target (union) with a count
            g, mult_t, _ = group_tolerant(g, dup_f, tol)
        elif dup_iou and g.shape[0] > 1:                                 # pixel-coincident curves only
            reps, cnt = group_coincident(g.flatten(1), dup_iou)
            g = g[torch.as_tensor(reps, device=dev)]
            mult_t = torch.as_tensor(cnt, device=dev)
        else:
            mult_t = torch.ones(g.shape[0], dtype=torch.long, device=dev)
        M = g.shape[0]
        n_inst += M
        stats["n_dup_targets"] += int((mult_t > 1).sum())
        zs = sem[b, 0].float()
        npos = union.sum()
        sem_bce = ((F.softplus(-zs) * union).sum() / (npos + 1.0)
                   + (F.softplus(zs) * zm2 * (1 - union)).sum() / (3.0 * npos + 500.0))
        ps = torch.sigmoid(zs) * zm2
        sem_dice = 1.0 - (2.0 * (ps * union).sum() + 1.0) / (ps.sum() + npos + 1.0)
        l_sem = sem_bce + sem_dice
        total = total + w_sem * l_sem / B
        stats["loss_sem"] += float(l_sem.detach())
        pooled = {}

        def targets_at(f):                                               # targets / zone max-pooled by an integer factor
            if f not in pooled:
                zp_ = F.max_pool2d(zm2[None, None], f)[0, 0]
                gp_ = (F.max_pool2d(g[None], f)[0] if M else g[:, ::f, ::f]) * zp_[None]
                pooled[f] = (gp_, zp_)
            return pooled[f]
        for li, (cls, masks, mlog, qlog) in enumerate(outs):
            last = li == L - 1
            z3 = masks[b].float()
            f = g.shape[-1] // z3.shape[-1] if z3.shape[-1] != g.shape[-1] else 1     # a coarser output head (coarse_aux)
            if not last and aux_pool > 1 and f == 1:                     # same-resolution output, pooled supervision
                z3 = F.max_pool2d(z3[None], aux_pool)[0]; f = aux_pool
            if f == 1:
                lm, st = _layer(z3, cls[b].float(), mlog[b].float(), qlog[b].float(), g, zm2, mult_t, w, tol, last, band=band)
            else:
                g_p, zm_p = targets_at(f)
                lm, st = _layer(z3, cls[b].float(), mlog[b].float(), qlog[b].float(), g_p, zm_p, mult_t, w, max(1, tol // f), last)
            per_layer[li] = per_layer[li] + lm
            if last:
                stats["loss_cls"] += st.get("cls", 0.0); stats["loss_bce"] += st.get("bce", 0.0); stats["loss_dice"] += st.get("dice", 0.0)
                stats["loss_row"] += st.get("row", 0.0); stats["loss_mult"] += st.get("mult", 0.0); stats["loss_qual"] += st.get("qual", 0.0)
                stats["n_match_good"] += st.get("good", 0); stats["f_sum"] += st.get("f", 0.0); stats["mult_ok"] += st.get("mult_ok", 0)
    denom = max(1, n_inst)
    for li in range(L):
        total = total + per_layer[li] / denom
    stats = {k: (v / denom if k.startswith("loss_") and k != "loss_sem" else v) for k, v in stats.items()}
    stats["loss_sem"] = stats["loss_sem"] / B
    stats["n_gt"] = n_inst
    return total, stats
