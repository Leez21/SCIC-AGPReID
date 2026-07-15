import logging
import os
import time
from datetime import timedelta

import torch
import torch.nn.functional as F
from torch.cuda import amp

from utils.meter import AverageMeter
from utils.metrics import R1_mAP_eval
from loss.triplet_loss import TripletLoss

logger = logging.getLogger("scic.train")

def _unwrapped(model):
    return model.module if hasattr(model, 'module') else model

def do_train_scic(cfg, model, train_loader, val_loader,
                  optimizer, scheduler, num_query, local_rank):
    device = "cuda"
    epochs = cfg.SOLVER.MAX_EPOCHS
    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD

    cal_temp = getattr(cfg.MODEL, 'CAL_TEMPERATURE', 0.07)
    w_cal    = cfg.MODEL.CAL_LOSS_WEIGHT
    w_tri    = cfg.MODEL.TRIPLET_LOSS_WEIGHT
    w_sc     = cfg.MODEL.SC_LOSS_WEIGHT
    tri_margin = cfg.SOLVER.MARGIN

    model.to(local_rank)
    scic = _unwrapped(model)

    triplet = TripletLoss(margin=tri_margin)
    scaler = amp.GradScaler()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    all_start_time = time.monotonic()

    for epoch in range(1, epochs + 1):
        start_time = time.time()
        loss_meter.reset(); acc_meter.reset()
        model.train()

        for n_iter, (img, vid, _, view_label) in enumerate(train_loader):
            optimizer.zero_grad()

            img = img.to(device, non_blocking=True)
            target = vid.to(device, non_blocking=True)
            B = img.shape[0]

            with amp.autocast(enabled=True):
                v = model(img)
                z = F.normalize(scic.consistent_predictor(F.normalize(v, dim=-1)), dim=1)
                v_cal, rect_info = scic.rectifier(v, z)

            # ---- calibration loss ----
            M_all = scic.consistent_memory.memory
            logits_z = torch.matmul(z, M_all.T) / cal_temp
            logits_K = torch.matmul(F.normalize(v_cal, dim=1), M_all.T) / cal_temp
            L_cal = F.cross_entropy(logits_z, target) + \
                    F.cross_entropy(logits_K, target)

            # ---- triplet loss ----
            feat_K = scic.bottleneck(v_cal)
            L_tri, _, _ = triplet(feat_K, target)

            # ---- self-consistency loss ----
            if w_sc > 0:
                z_1 = scic.consistent_predictor(F.normalize(v_cal, dim=-1))
                z_1 = F.normalize(z_1, dim=1)
                L_sc = w_sc * (1.0 - F.cosine_similarity(z, z_1, dim=-1).mean())
            else:
                L_sc = torch.tensor(0.0, device=device)

            L_total = w_cal * L_cal + w_tri * L_tri + L_sc

            scaler.scale(L_total).backward()
            scaler.step(optimizer); scaler.update()

            # ---- CM update ----
            with torch.no_grad():
                scic.consistent_memory.update(z.detach(), target)

            acc = (logits_z.max(1)[1] == target).float().mean()
            loss_meter.update(L_total.item(), B)
            acc_meter.update(acc.item(), 1)

            if (n_iter + 1) % log_period == 0:
                logger.info(
                    f"Epoch[{epoch}] Iter[{n_iter+1}/{len(train_loader)}] "
                    f"Loss:{loss_meter.avg:.3f} Acc:{acc_meter.avg:.3f} "
                    f"L_cal:{L_cal.item():.3f} L_tri:{L_tri.item():.3f} "
                    f"L_sc:{L_sc.item():.3f}"
                )

        end_time = time.time()
        tpb = (end_time - start_time) / max(n_iter + 1, 1)
        logger.info(f"Epoch {epoch} done. Time/batch:{tpb:.3f}s "
                    f"Speed:{train_loader.batch_size/tpb:.1f}s/s")
        scheduler.step()

        if epoch % checkpoint_period == 0:
            path = os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME+'-SCIC.pth')
            torch.save(model.state_dict(), path)

        if epoch % eval_period == 0:
            _evaluate(cfg, model, val_loader, evaluator, epoch)

    logger.info(f"SCIC done. Total: {timedelta(seconds=time.monotonic()-all_start_time)}")

@torch.no_grad()
def _evaluate(cfg, model, val_loader, evaluator, epoch):
    model.eval(); evaluator.reset()
    scic = _unwrapped(model)
    for img, pid, camid, _, _, _ in val_loader:
        img = img.to("cuda")
        evaluator.update((scic.inference(img), pid, camid))
    cmc, mAP, mINP, _, _, _, _, _ = evaluator.compute()
    logger.info(f"Epoch {epoch}: mAP:{mAP:.1%} mINP:{mINP:.1%} R1:{cmc[0]:.1%}")
    torch.cuda.empty_cache(); model.train()

@torch.no_grad()
def do_inference(cfg, model, val_loader, num_query):
    logger = logging.getLogger("scic.test"); logger.info("SCIC inference")
    evaluator = R1_mAP_eval(num_query, 50, feat_norm=cfg.TEST.FEAT_NORM)
    evaluator.reset()
    model.to("cuda"); model.eval()
    scic = _unwrapped(model)
    for img, pid, camid, _, _, _ in val_loader:
        img = img.to("cuda")
        evaluator.update((scic.inference(img), pid, camid))
    cmc, mAP, mINP, _, _, _, _, _ = evaluator.compute()
    logger.info(f"mAP:{mAP:.1%} mINP:{mINP:.1%} R1:{cmc[0]:.1%}")
    return cmc[0], cmc[4], mAP, mINP
