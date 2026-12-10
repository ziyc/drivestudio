"""Shared-weight ENet edits of a Stage 20 scene window (legacy final-loss and G3R/GenRe Algorithm A4 per-step supervision)."""
from copy import copy
import math

import torch
from torch.utils.checkpoint import checkpoint

import features as D

ARCHS = ("p", "s")
MODES = ("A", "I", "C", "B")  # base only, +image, +camera, +image+camera
EXTRA_HALF = D.NEXTRA // 2
IMAGE_SLICES = (slice(0, D.DESC), slice(EXTRA_HALF, EXTRA_HALF + D.DESC))
CAMERA_SLICES = (slice(D.DESC, EXTRA_HALF), slice(EXTRA_HALF + D.DESC, D.NEXTRA))
GAMMA_MIN = 0.2


def step_gamma(step_idx, edits, gamma_min=GAMMA_MIN):
    """Cosine step-size decay (G3R Eq. 4): 1.0 at t=0, smoothly decaying toward gamma_min at t=T-1."""
    if edits <= 1 or not D.S.STEP_SUPERVISION:
        return 1.0
    progress = step_idx / float(edits)
    return gamma_min + 0.5 * (1.0 - gamma_min) * (1.0 + math.cos(math.pi * progress))


def mask_extra(xe, mode):
    """Select the Stage 20 extra feature subset while keeping input width fixed at 200.

    s20_enet.lift lays out xe (74 ch) as two 37-channel blocks (photos, run2):
      [0:32]  photo VGG16 image descriptor   [32:37] photo camera/pose (valid, dist, dir)
      [37:69] run2  VGG16 image descriptor   [69:74] run2  camera/pose (valid, dist, dir)
    """
    if mode not in MODES:
        raise ValueError(f"Unsupported feature ablation mode: {mode}")
    if xe.shape[1] != D.NEXTRA:
        raise ValueError(f"Expected {D.NEXTRA} extra feature channels, got {xe.shape[1]}")
    if mode == "B":
        return xe
    masked = torch.zeros_like(xe)
    if mode == "A":
        return masked
    slices = IMAGE_SLICES if mode == "I" else CAMERA_SLICES
    for sl in slices:
        masked[:, sl] = xe[:, sl]
    return masked


def _update_seen(seen, photo_grad, shifted_grad):
    """Include newly exposed Gaussians whose gradients became non-zero after an earlier peeling step."""
    active = seen.clone()
    for g_dict in (photo_grad, shifted_grad):
        for g in g_dict.values():
            active |= g.flatten(1).abs().sum(1) > 0
    return active


def _wants_live_vgg(W, mode):
    return bool(D.S.LIVE_VGG) and mode != "A" and hasattr(W, "spat") and hasattr(W, "sc")


def feedback_grads(W, delta, views, photos, collect_xe=False, xe_dtype=None):
    """Compute (photo_grad, shifted_grad) at W.base + delta without mutating W.base.

    When collect_xe=True, fuses live Stage 20 VGG+pose lifting into the same renders and LPIPS
    VGG16 forwards (zero extra renders, zero extra VGG forwards) and returns a 4-tuple
    (cur_base, photo_grad, shifted_grad, live_xe).
    """
    if any(v not in W.masks for v in views):
        raise ValueError("Feedback requires shifted masks frozen from the unedited scene")
    if not collect_xe:
        current = copy(W)
        current.base = {k: W.base[k].detach() + delta[k].detach() for k in D.GROUPS}
        try:
            with torch.enable_grad():
                photo_grad = current.grads([], photos)
                shifted_grad = current.grads(views, [])
            return current.base, photo_grad, shifted_grad
        finally:
            W.restore()

    cur_base = {k: W.base[k].detach() + delta[k].detach() for k in D.GROUPS}
    cur_means = cur_base["_means"]
    live_lift = D.LiveLift(len(cur_means), cur_means.device)
    prev_capture = getattr(W, "_capture_vgg", False)
    W._capture_vgg = True
    try:
        with torch.enable_grad():
            leaf_v = {k: cur_base[k].clone().requires_grad_(True) for k in D.GROUPS}
            if views:
                W.set_params(leaf_v)
                for v in views:
                    x, m = W.shifted(v, grad=True)
                    (W.photo_loss(x, W.fixed(v), m) / len(views)).backward()
                    live_lift.add("run2", W, cur_means)
            shifted_grad = {
                k: (leaf_v[k].grad if leaf_v[k].grad is not None else torch.zeros_like(leaf_v[k])).detach().clone()
                for k in D.GROUPS
            }

            leaf_p = {k: cur_base[k].clone().requires_grad_(True) for k in D.GROUPS}
            if photos:
                W.set_params(leaf_p)
                for t in photos:
                    x, y, m = W.photo(t, held_out=False, grad=True)
                    (W.photo_loss(x, y, m) / len(photos)).backward()
                    live_lift.add("photos", W, cur_means)
            photo_grad = {
                k: (leaf_p[k].grad if leaf_p[k].grad is not None else torch.zeros_like(leaf_p[k])).detach().clone()
                for k in D.GROUPS
            }
        live_xe = live_lift.finalize(xe_dtype or cur_means.dtype)
        return cur_base, photo_grad, shifted_grad, live_xe
    finally:
        W._capture_vgg = prev_capture
        W._last_view = None
        W._last_vgg_diff = None
        W.restore()


def feedback(W, delta, fw, views, photos, seen=None, mode="B"):
    """Refresh own-state, renderer-gradient, and (when LIVE_VGG=True) live VGG+pose features."""
    collect_xe = _wants_live_vgg(W, mode)
    if collect_xe:
        cur_base, photo_grad, shifted_grad, live_xe = feedback_grads(
            W, delta, views, photos, collect_xe=True, xe_dtype=fw["xe"].dtype
        )
    else:
        cur_base, photo_grad, shifted_grad = feedback_grads(W, delta, views, photos)
        live_xe = fw["xe"]
    active_seen = fw["seen"] if seen is None else seen
    if D.S.STEP_SUPERVISION:
        active_seen = _update_seen(active_seen, photo_grad, shifted_grad)
    xb = D.E.features(cur_base, photo_grad, shifted_grad, active_seen).to(fw["xb"].dtype)
    if not torch.isfinite(xb).all():
        raise FloatingPointError("Nonfinite Stage 21 feedback features")
    return dict(fw, xb=xb, xe=live_xe, seen=active_seen)


def step_loss_and_grads(W, delta, views, photos, grad_scale=1.0, collect_xe=False, xe_dtype=None):
    """Evaluate Stage 17 loss at W.base + delta, backprop into delta, and return raw (photo_grad, shifted_grad).

    photo_grad and shifted_grad match Views.grads([], photos) and Views.grads(views, []) exactly,
    so the caller reuses them to build the next step's feedback features with zero extra renders.
    When collect_xe=True, also fuses live Stage 20 VGG+pose lifting into the same views and returns
    a 4-tuple (tot, photo_grad, shifted_grad, live_xe).
    """
    if any(v not in W.masks for v in views):
        raise ValueError("Per-step supervision requires shifted masks frozen from the unedited scene")
    tot = {"run2": 0.0, "photos": 0.0}
    cur_means = (W.base["_means"].detach() + delta["_means"].detach()) if collect_xe else None
    live_lift = D.LiveLift(len(cur_means), cur_means.device) if collect_xe else None
    prev_capture = getattr(W, "_capture_vgg", False)
    if collect_xe:
        W._capture_vgg = True
    try:
        leaf_v = {k: delta[k].detach().requires_grad_(True) for k in D.GROUPS}
        if views:
            for v in views:
                W.set_params({k: W.base[k] + leaf_v[k] for k in D.GROUPS})
                x, m = W.shifted(v, grad=True)
                loss_v = W.photo_loss(x, W.fixed(v), m) / len(views)
                loss_v.backward()
                if live_lift is not None:
                    live_lift.add("run2", W, cur_means)
                tot["run2"] += D.W_NOVEL * float(loss_v)
        shifted_grad = {
            k: (leaf_v[k].grad if leaf_v[k].grad is not None else torch.zeros_like(leaf_v[k])).detach().clone()
            for k in D.GROUPS
        }

        leaf_p = {k: delta[k].detach().requires_grad_(True) for k in D.GROUPS}
        if photos:
            for t in photos:
                W.set_params({k: W.base[k] + leaf_p[k] for k in D.GROUPS})
                x, y, m = W.photo(t, held_out=False, grad=True)
                loss_p = W.photo_loss(x, y, m) / len(photos)
                loss_p.backward()
                if live_lift is not None:
                    live_lift.add("photos", W, cur_means)
                tot["photos"] += float(loss_p)
        photo_grad = {
            k: (leaf_p[k].grad if leaf_p[k].grad is not None else torch.zeros_like(leaf_p[k])).detach().clone()
            for k in D.GROUPS
        }
    finally:
        W._capture_vgg = prev_capture
        W._last_view = None
        W._last_vgg_diff = None
        W.restore()

    combined = [(photo_grad[k] + D.W_NOVEL * shifted_grad[k]) * grad_scale for k in D.GROUPS]
    torch.autograd.backward([delta[k] for k in D.GROUPS], combined)
    if collect_xe:
        live_xe = live_lift.finalize(xe_dtype or cur_means.dtype)
        return tot, photo_grad, shifted_grad, live_xe
    return tot, photo_grad, shifted_grad


def _validate_rollout_args(edits, arm, vox):
    if edits not in (1, 3, 12):
        raise ValueError("edits must be 1, 3 or 12")
    if not isinstance(arm, str) or len(arm) != 2 or arm[0] not in ARCHS or arm[1] not in MODES:
        raise ValueError(f"Unsupported arm {arm!r}; expected arch in {ARCHS} and mode in {MODES}")
    if arm[0] == "s" and vox is None:
        raise ValueError("Sparse U-Net rollout requires voxel structure vox")


def rollout(W, net, Fs, fw, views, photos, edits, arm="pB", vox=None):
    """Return the final delta from the original base; inference and legacy training share this path.

    The first edit uses Stage 20's full-window feature cache. Later edits refresh
    gradients on the caller's same view sample at the current state. When STEP_SUPERVISION
    is active (G3R/GenRe full-fix mode), each step applies cosine decay gamma(t), timestep
    conditioning t/T, and expands active_seen to cover newly unoccluded Gaussians.
    """
    _validate_rollout_args(edits, arm, vox)
    lo, hi = D.E.group_bounds()
    base = W.base
    arch, mode = arm[0], arm[1]
    structure = Fs["tree"] if arch == "p" else vox
    step_sup = bool(D.S.STEP_SUPERVISION)

    def predict(xb, xe_cur, previous, seen_mask, step_idx):
        inputs = dict(x=torch.cat([xb, mask_extra(xe_cur, mode)], 1), seen=seen_mask, tree=structure)
        progress = (step_idx / float(edits)) if step_sup else None
        gamma = step_gamma(step_idx, edits)
        step = D.E.edit(net, inputs, base, step_progress=progress, step_scale=gamma)
        if previous is None:
            return step
        return {k: (previous[k] + step[k]).clamp(lo[k], hi[k]) for k in D.GROUPS}

    checkpointed = (edits == 12 or (edits == 3 and arch == "s")) and net.training and torch.is_grad_enabled()
    delta = None
    active_seen = fw["seen"]
    xe_cur = fw["xe"]
    for step_idx in range(edits):
        if delta is None:
            xb = fw["xb"]
        else:
            fb = feedback(W, delta, fw, views, photos, seen=active_seen, mode=mode)
            xb, xe_cur, active_seen = fb["xb"], fb["xe"], fb["seen"]
        if checkpointed:
            delta = checkpoint(predict, xb, xe_cur, delta, active_seen, step_idx, use_reentrant=False)
        else:
            delta = predict(xb, xe_cur, delta, active_seen, step_idx)
    return delta


def train_step(W, net, Fs, fw, views, photos, edits, arm="pB", vox=None):
    """Run one training update's forward+backward pass (G3R/GenRe per-step supervision when STEP_SUPERVISION=True).

    When STEP_SUPERVISION is True, every intermediate step t=0..T-1 is directly supervised against
    the rendering loss at base + delta_{t+1} (scaled by 1/T so optimizer budget is matched across depths),
    states are detached between steps, and each step's raw gradients (and live VGG+pose features when
    LIVE_VGG=True) are reused directly as the next step's feedback input (zero extra renders).
    """
    _validate_rollout_args(edits, arm, vox)
    if not D.S.STEP_SUPERVISION:
        delta = rollout(W, net, Fs, fw, views, photos, edits, arm=arm, vox=vox)
        return D.step_loss(W, delta, views, photos)

    lo, hi = D.E.group_bounds()
    base = W.base
    arch, mode = arm[0], arm[1]
    structure = Fs["tree"] if arch == "p" else vox
    xe = mask_extra(fw["xe"], mode)
    xb = fw["xb"]
    active_seen = fw["seen"].clone()
    delta = None
    step_totals = []
    use_live_vgg = _wants_live_vgg(W, mode)

    for step_idx in range(edits):
        gamma = step_gamma(step_idx, edits)
        progress = step_idx / float(edits)
        inputs = dict(x=torch.cat([xb, xe], 1), seen=active_seen, tree=structure)
        step = D.E.edit(net, inputs, base, step_progress=progress, step_scale=gamma)
        if delta is None:
            cand = step
        else:
            cand = {k: (delta[k] + step[k]).clamp(lo[k], hi[k]) for k in D.GROUPS}
        want_xe = use_live_vgg and (step_idx + 1 < edits)
        if want_xe:
            totals_t, photo_grad, shifted_grad, live_xe = step_loss_and_grads(
                W, cand, views, photos, grad_scale=1.0 / edits, collect_xe=True, xe_dtype=fw["xe"].dtype
            )
        else:
            totals_t, photo_grad, shifted_grad = step_loss_and_grads(
                W, cand, views, photos, grad_scale=1.0 / edits
            )
            live_xe = None
        if not all(math.isfinite(v) for v in totals_t.values()):
            raise FloatingPointError(f"Nonfinite per-step loss at step {step_idx}: {totals_t}")
        step_totals.append(totals_t)
        delta = {k: cand[k].detach() for k in D.GROUPS}
        if step_idx + 1 < edits:
            active_seen = _update_seen(active_seen, photo_grad, shifted_grad)
            cur_base = {k: base[k].detach() + delta[k] for k in D.GROUPS}
            xb = D.E.features(cur_base, photo_grad, shifted_grad, active_seen).to(fw["xb"].dtype)
            if not torch.isfinite(xb).all():
                raise FloatingPointError("Nonfinite Stage 21 feedback features")
            if live_xe is not None:
                xe = mask_extra(live_xe, mode)
        del step, cand, photo_grad, shifted_grad, live_xe

    out = dict(step_totals[-1])
    out["step0_photos"] = step_totals[0]["photos"]
    out["step0_run2"] = step_totals[0]["run2"]
    return out
