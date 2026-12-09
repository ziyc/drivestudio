"""Fine-tune DifixFT on the side-camera pairs: the LiDAR model (--views 3) and its control (--views 2), same everything else.

Starts from difix_ref (check_equiv.py: step 0 matches the official pipeline at ~65 dB). Settings follow Difix3D's
train_difix.py defaults where it has one: L2 + LPIPS(vgg), + Gram loss x1 after 2000 steps on a shared 400 px crop;
AdamW lr 5e-6 (betas 0.9/0.999, wd 1e-2, eps 1e-8), constant after 500 warmup steps; grad-norm clip 1; batch 4
(1 x 4 gradient accumulation here). Ours: the loss is on view 0 only, for both models (Difix3D also asks the model to
reproduce the reference view); 512x768 input; bf16 autocast; UNet gradient checkpointing; final checkpoint kept (no
selection on validation). No wandb or any other tracker: logs go to <out>/log.txt and <out>/val.json only, so no scene
image leaves the server.
python train.py --views 3 --out runs/lidar   (~/aris_experiments/.venv_difix; HF_HOME=~/aris_experiments/hf_cache
       HF_HUB_OFFLINE=1 TORCH_HOME=~/aris_experiments/torch_cache)
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

import lpips
import torch
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import difix as D  # noqa: E402
from loss import gram_loss  # noqa: E402  (Difix3D src, on the path via difix_ft)

VGG_NORM = torchvision.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--views", type=int, choices=(2, 3, 4), required=True, help="4 = + the v2 depth view (pairs_v2.json)")
    p.add_argument("--out", required=True)
    p.add_argument("--data", default="data/pairs.json")
    p.add_argument("--steps", type=int, default=3000, help="optimizer steps (each = --accum samples)")
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--gram_after", type=int, default=2000)
    p.add_argument("--val_every", type=int, default=500)
    p.add_argument("--n_val", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--front", default="", help="front_export.py's data/front_pairs.json: every odd micro-batch is a front pair "
                   "(with --accum 4: exactly 2 side + 2 front per step); without it the run is as before")
    p.add_argument("--save_at", type=int, default=0, help="also keep a copy of the weights at this step (model_<step>.pt); "
                   "model.pt is overwritten every 1000 steps. --gram_after above --steps turns Gram off")
    a = p.parse_args()
    # run.json (2026-11-29): what trained this checkpoint, and whether it finished; fresh output directories only, so a
    # restart can never pass an intermediate model.pt off as final (eval2.py checks final_step == steps)
    assert not os.path.exists(f"{a.out}/run.json"), f"{a.out} already has a run: use a fresh --out"
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    data = json.load(open(a.data))
    front = json.load(open(a.front))["train"] if a.front else []
    assert bool(a.front) == bool(front), f"{a.front} has no pairs"  # else a mixed run would silently train side-only
    run = dict(args=vars(a), data=os.path.abspath(a.data), data_tag=data.get("v2", {}).get("tag", "v1"),
               started=time.strftime("%Y-%m-%d %H:%M"), final_step=0, done=False)
    json.dump(run, open(f"{a.out}/run.json", "w"), indent=1)
    train = D.Pairs(data["train"], a.views)
    val = D.Pairs(random.Random(1).sample(data["val"], a.n_val), a.views)  # the same 40 for both models
    dl = torch.utils.data.DataLoader(train, batch_size=1, shuffle=True, num_workers=4, drop_last=True,
                                     generator=torch.Generator().manual_seed(a.seed))
    fit = None
    if front:
        assert a.accum % 2 == 0, "--front needs an even --accum"
        assert {i["scene"] for i in front} <= set(data["scenes"]["train"]), "a front pair is not from a train scene"
        fdl = torch.utils.data.DataLoader(D.Pairs(front, a.views), batch_size=1, shuffle=True, num_workers=4, drop_last=True,
                                          generator=torch.Generator().manual_seed(a.seed + 1000))
        fit = iter(fdl)
    drawn = dict(side=[], front=[])  # item indices in the order they were used, hashed into run.json at the end
    net = D.DifixFT(views=a.views).cuda()
    params = net.trainable()
    net.unet.enable_gradient_checkpointing()
    net.train()
    lp = lpips.LPIPS(net="vgg", verbose=False).cuda().eval().requires_grad_(False)
    vgg = torchvision.models.vgg16(weights="IMAGENET1K_V1").features.cuda().eval().requires_grad_(False)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))
    log = open(f"{a.out}/log.txt", "a")
    print(f"views {a.views}: {len(train)} training pairs, {sum(q.numel() for q in params) / 1e6:.0f}M trainable", file=log, flush=True)
    vals, step, t0, it = [], 0, time.time(), iter(dl)

    def validate():
        net.eval()
        l2 = lpv = 0.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for b in torch.utils.data.DataLoader(val, batch_size=1):
                y, o = b["y"].cuda(), net(b["x"].cuda(), sample=False).float()
                l2 += float(F.mse_loss(o, y))
                lpv += float(lp(o, y).mean())
        net.train()
        vals.append(dict(step=step, l2=l2 / len(val), lpips=lpv / len(val)))
        json.dump(vals, open(f"{a.out}/val.json", "w"), indent=1)
        print(f"val step {step}: l2 {vals[-1]['l2']:.4f} lpips {vals[-1]['lpips']:.4f}", file=log, flush=True)

    validate()  # step 0 = difix_ref
    while step < a.steps:
        terms = dict(l2=0.0, lpips=0.0, gram=0.0)
        for micro in range(a.accum):
            use_front = bool(front) and micro % 2 == 1
            try:
                b = next(fit if use_front else it)
            except StopIteration:
                if use_front:
                    fit = iter(fdl)
                else:
                    it = iter(dl)
                b = next(fit if use_front else it)
            drawn["front" if use_front else "side"].append(int(b["i"]))
            x, y = b["x"].cuda(), b["y"].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(x).float()
            l2, lpl = F.mse_loss(o, y), lp(o, y).mean()
            loss = l2 + lpl
            if step >= a.gram_after:
                H, W = o.shape[-2:]
                top, left = random.randint(0, H - 400), random.randint(0, W - 400)
                cr = lambda t: VGG_NORM(t * 0.5 + 0.5)[..., top:top + 400, left:left + 400]
                g = gram_loss(cr(o), cr(y), vgg)
                loss = loss + g
                terms["gram"] += float(g) / a.accum
            (loss / a.accum).backward()
            terms["l2"] += float(l2) / a.accum
            terms["lpips"] += float(lpl) / a.accum
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 50 == 0:
            print(f"step {step}/{a.steps} " + " ".join(f"{k} {v:.4f}" for k, v in terms.items())
                  + f" lr {sched.get_last_lr()[0]:.2e} {(time.time() - t0) / step:.1f} s/step", file=log, flush=True)
        if step % a.val_every == 0 or step == a.steps:
            validate()
        if step == a.save_at:
            torch.save(net.state_to_save(), f"{a.out}/model_{step}.pt")
        if step % 1000 == 0 or step == a.steps:
            torch.save(net.state_to_save(), f"{a.out}/model.pt")
            run["final_step"] = step
            sha = lambda v: hashlib.sha1(json.dumps(v).encode()).hexdigest()
            run["draws"] = dict(side=len(drawn["side"]), front=len(drawn["front"]), unique_side=len(set(drawn["side"])),
                                unique_front=len(set(drawn["front"])), sha1_side=sha(drawn["side"]), sha1_front=sha(drawn["front"]),
                                sha1_side_first_6000=sha(drawn["side"][:6000]))
            json.dump(run, open(f"{a.out}/run.json", "w"), indent=1)
    print(f"done in {(time.time() - t0) / 3600:.1f} h", file=log, flush=True)
    run["done"] = run["final_step"] == a.steps
    json.dump(run, open(f"{a.out}/run.json", "w"), indent=1)


if __name__ == "__main__":
    main()
