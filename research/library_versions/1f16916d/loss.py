"""Set loss for CurveFormer: Hungarian matching of queries to annotated curves, zone-aware.

Only the evaluation zone carries supervision:
  * mask losses are computed on zone pixels only (outside it real curves exist but nobody annotated them);
  * an unmatched query is pushed to "no object" only if its mask lies (mostly) inside the zone - a curve predicted in
    a track where annotators did not work is neither right nor wrong.
Mask loss per matched pair = balanced BCE (positives averaged over the curve's pixels, negatives summed and divided
by a multiple of that count, so a false blob the size of the curve costs as much as missing it) + Dice.
"""
import torch, torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def pair_costs(z, t, zm, neg_div=3.0, eps=1.0):
    """z: (N, P) logits, t: (M, P) {0,1} float (already restricted to the zone), zm: (P,) zone {0,1}.
    Returns bce (N, M) and dice (N, M)."""
    sp_pos = F.softplus(-z) * zm            # cost of calling a positive pixel negative
    sp_neg = F.softplus(z) * zm
    prob = torch.sigmoid(z) * zm
    npos = t.sum(1)                         # (M,)
    pos_term = (sp_pos @ t.T) / (npos[None] + eps)
    neg_term = (sp_neg.sum(1, keepdim=True) - sp_neg @ t.T) / (neg_div * npos[None] + 50.0)
    inter = prob @ t.T
    dice = 1.0 - (2.0 * inter + eps) / (prob.sum(1, keepdim=True) + npos[None] + eps)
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


def set_loss(outs, sem, gt, nk, zone, w_cls=2.0, w_bce=2.0, w_dice=5.0, w_noobj=0.5, w_sem=1.0, min_px=12, w_row=1.0, w_mult=1.0, dup_iou=0.85, w_qual=1.0, tol=2):
    """outs: list of (cls (B,N), masks (B,N,h,w)); sem: (B,1,h,w); gt: (B,K,h,w) bool; nk: (B,); zone: (B,1,h,w) bool."""
    B = gt.shape[0]
    L = len(outs)
    dev = gt.device
    stats = dict(loss_cls=0.0, loss_bce=0.0, loss_dice=0.0, loss_row=0.0, loss_mult=0.0, loss_qual=0.0, loss_sem=0.0, n_gt=0,
                 n_match_good=0, n_dup_targets=0, mult_ok=0, f_sum=0.0)
    hh, ww = gt.shape[-2:]
    total = torch.zeros((), device=dev)
    n_inst = 0
    per_layer = [torch.zeros((), device=dev) for _ in range(L)]
    for b in range(B):
        zm = zone[b].flatten().float()                                   # (P,)
        t_all = gt[b, : int(nk[b])].flatten(1).float() * zm[None]        # (M, P)
        keep = t_all.sum(1) >= min_px                                    # curves with too little inside the zone are dropped
        t = t_all[keep]
        union = (t.sum(0) > 0).float()                                   # semantic (union) target inside the zone
        if dup_iou and t.shape[0] > 1:                                   # coincident curves -> one target with a count
            reps, cnt = group_coincident(t, dup_iou)
            t = t[torch.as_tensor(reps, device=dev)]
            mult_t = torch.as_tensor(cnt, device=dev)
        else:
            mult_t = torch.ones(t.shape[0], dtype=torch.long, device=dev)
        M = t.shape[0]
        n_inst += M
        stats["n_dup_targets"] += int((mult_t > 1).sum())
        zs = sem[b].flatten().float()
        npos = union.sum()
        sem_bce = ((F.softplus(-zs) * union).sum() / (npos + 1.0)
                   + (F.softplus(zs) * zm * (1 - union)).sum() / (3.0 * npos + 500.0))
        ps = torch.sigmoid(zs) * zm
        sem_dice = 1.0 - (2.0 * (ps * union).sum() + 1.0) / (ps.sum() + npos + 1.0)
        l_sem = sem_bce + sem_dice
        total = total + w_sem * l_sem / B
        stats["loss_sem"] += float(l_sem.detach())
        for li, (cls, masks, mlog, qlog) in enumerate(outs):
            z = masks[b].flatten(1).float()                              # (N, P)
            c = cls[b].float()                                           # (N,)
            N = z.shape[0]
            target = torch.zeros(N, device=dev)
            weight = torch.full((N,), w_noobj, device=dev)
            with torch.no_grad():
                pm = (z > 0).float()
                tot = pm.sum(1); ins = (pm * zm[None]).sum(1)
                outside = (tot > 20) & (ins < 0.5 * tot)                 # mostly outside the zone: no opinion
                weight[outside] = 0.0
            if M > 0:
                with torch.no_grad():
                    bce_c, dice_c = pair_costs(z, t, zm)
                    cost = w_bce * bce_c + w_dice * dice_c - w_cls * torch.sigmoid(c)[:, None]
                    cost = torch.nan_to_num(cost, nan=1e4, posinf=1e4, neginf=-1e4)
                    ri, ci = linear_sum_assignment(cost.cpu().numpy())
                ri = torch.as_tensor(ri, device=dev); ci = torch.as_tensor(ci, device=dev)
                zz = z[ri]; tt = t[ci]
                npos_m = tt.sum(1)
                l_bce = ((F.softplus(-zz) * tt).sum(1) / (npos_m + 1.0)
                         + (F.softplus(zz) * zm[None] * (1 - tt)).sum(1) / (3.0 * npos_m + 50.0))
                pp = torch.sigmoid(zz) * zm[None]
                l_dice = 1.0 - (2.0 * (pp * tt).sum(1) + 1.0) / (pp.sum(1) + npos_m + 1.0)
                target[ri] = 1.0; weight[ri] = 1.0
                lm = w_bce * l_bce.sum() + w_dice * l_dice.sum()
                if w_row > 0:
                    # row-wise term: in every row where the curve is present, the softmax of the query's logits over the
                    # zone cells of that row must put its mass on the annotated interval (a curve is a function x(y))
                    zr = zz.view(-1, hh, ww).masked_fill(zm.view(1, hh, ww) < 0.5, -1e4)
                    tr = tt.view(-1, hh, ww)
                    present = tr.sum(-1) > 0
                    l_row = ((torch.logsumexp(zr, -1) - torch.logsumexp(zr.masked_fill(tr < 0.5, -1e4), -1)) * present).sum(1) \
                        / present.sum(1).clamp(min=1)
                    lm = lm + w_row * l_row.sum()
                    if li == L - 1:
                        stats["loss_row"] += float(l_row.detach().sum())
                if w_mult > 0:
                    ml = mlog[b].float()[ri]                                   # (m, max_mult)
                    mt_ = (mult_t[ci].clamp(max=ml.shape[1]) - 1)
                    l_mult = F.cross_entropy(ml, mt_, reduction="sum")
                    lm = lm + w_mult * l_mult
                    if li == L - 1:
                        stats["loss_mult"] += float(l_mult.detach()); stats["mult_ok"] += int((ml.argmax(1) == mt_).sum())
                with torch.no_grad():                                      # the metric's F, on masks: precision / recall within `tol` cells
                    pr = (zz.view(-1, hh, ww) > 0).float() * zm.view(1, hh, ww)
                    gm = tt.view(-1, hh, ww)
                    gd = F.max_pool2d(gm, 2 * tol + 1, 1, tol); pd_ = F.max_pool2d(pr, 2 * tol + 1, 1, tol)
                    prec = (pr * gd).sum((1, 2)) / pr.sum((1, 2)).clamp(min=1.0)
                    rec = (gm * pd_).sum((1, 2)) / gm.sum((1, 2)).clamp(min=1.0)
                    f_tol = 2 * prec * rec / (prec + rec).clamp(min=1e-6)
                if w_qual > 0:
                    l_qual = F.binary_cross_entropy_with_logits(qlog[b].float()[ri], f_tol, reduction="sum")
                    lm = lm + w_qual * l_qual
                    if li == L - 1:
                        stats["loss_qual"] += float(l_qual.detach())
                if li == L - 1:
                    stats["loss_bce"] += float(l_bce.detach().sum()); stats["loss_dice"] += float(l_dice.detach().sum())
                    stats["n_match_good"] += int((f_tol >= 0.5).sum()); stats["f_sum"] += float(f_tol.sum())
            else:
                lm = z.sum() * 0.0
            l_cls = (F.binary_cross_entropy_with_logits(c, target, reduction="none") * weight).sum()
            per_layer[li] = per_layer[li] + lm + w_cls * l_cls
            if li == L - 1:
                stats["loss_cls"] += float(l_cls.detach())
    denom = max(1, n_inst)
    for li in range(L):
        total = total + per_layer[li] / denom
    stats = {k: (v / denom if k.startswith("loss_") and k != "loss_sem" else v) for k, v in stats.items()}
    stats["loss_sem"] = stats["loss_sem"] / B
    stats["n_gt"] = n_inst
    return total, stats
