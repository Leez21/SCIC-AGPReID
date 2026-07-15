import argparse
import os
import random
import numpy as np
import torch

from config import cfg
from utils.logger import setup_logger
from datasets.make_dataloader import make_dataloader
from model.scic import make_model
from solver.make_optimizer_scic import make_optimizer_scic
from solver.lr_scheduler import WarmupMultiStepLR
from processor.processor import do_train_scic

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="SCIC Training")
    parser.add_argument("--config_file", default="configs/scic.yml",
                        help="path to config file", type=str)
    parser.add_argument("opts", help="Modify config options",
                        default=None, nargs=argparse.REMAINDER)
    parser.add_argument("--local_rank", default=0, type=int)
    args = parser.parse_args()

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    set_seed(cfg.SOLVER.SEED)

    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("scic", output_dir, if_train=True)
    logger.info("Saving model to directory: {}".format(cfg.OUTPUT_DIR))
    logger.info(args)

    with open(args.config_file, 'r') as cf:
        logger.info("\n" + cf.read())
    logger.info("Using configuration:\n{}".format(cfg))

    train_loader, _, _, val_loader, num_query, num_classes, view_num = \
        make_dataloader(cfg)

    model = make_model(cfg, num_class=num_classes)

    model.initialise_anchors()
    model.free_text_encoder()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    logger.info(f"Params — trainable: {trainable/1e6:.2f}M  total: {total/1e6:.2f}M")

    optimizer = make_optimizer_scic(cfg, model)

    scheduler = WarmupMultiStepLR(
        optimizer, cfg.SOLVER.STEPS, cfg.SOLVER.GAMMA,
        cfg.SOLVER.WARMUP_FACTOR, cfg.SOLVER.WARMUP_ITERS,
        cfg.SOLVER.WARMUP_METHOD,
    )

    do_train_scic(
        cfg, model, train_loader, val_loader,
        optimizer, scheduler,
        num_query, args.local_rank,
    )
