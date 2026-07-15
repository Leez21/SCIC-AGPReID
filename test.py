import os
from config import cfg
import argparse
from datasets.make_dataloader import make_dataloader
from model.scic import make_model
from processor.processor import do_inference
from processor.evaluator import evaluate_dataset
from utils.logger import setup_logger

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SCIC Testing")
    parser.add_argument(
        "--config_file", default="configs/scic.yml", help="path to config file", type=str
    )
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)

    args = parser.parse_args()

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("scic", output_dir, if_train=False)
    logger.info(args)

    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID

    train_loader, _, train_loader_normal, val_loader, num_query, num_classes, view_num = make_dataloader(cfg)
    model = make_model(cfg, num_class=num_classes)
    model.free_text_encoder()
    model.load_param(cfg.TEST.WEIGHT)

    dataset_name = cfg.DATASETS.NAMES
    if dataset_name.startswith('cargo'):
        evaluate_dataset(cfg, model, logger, 'cargo')
    elif dataset_name.startswith('agreidv1'):
        evaluate_dataset(cfg, model, logger, 'agreidv1')
    elif dataset_name.startswith('agreidv2'):
        evaluate_dataset(cfg, model, logger, 'agreidv2')
    elif dataset_name.startswith('lagper'):
        evaluate_dataset(cfg, model, logger, 'lagper')
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
