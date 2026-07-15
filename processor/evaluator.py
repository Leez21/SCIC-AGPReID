from datasets.make_dataloader import make_dataloader
from processor.processor import do_inference

EVAL_PROTOCOLS = {
    'cargo': {
        'name': 'CARGO',
        'protocols': ['cargo', 'cargo_gg', 'cargo_aa', 'cargo_ag'],
        'labels':   ['ALL',  'G->G',     'A->A',     'A<=>G'],
    },
    'agreidv1': {
        'name': 'AG-ReID.v1',
        'protocols': ['agreidv1', 'agreidv1_a2g', 'agreidv1_g2a'],
        'labels':   ['ALL',      'A->G',         'G->A'],
    },
    'agreidv2': {
        'name': 'AG-ReID.v2',
        'protocols': ['agreidv2', 'agreidv2_a2c', 'agreidv2_c2a', 'agreidv2_a2w', 'agreidv2_w2a'],
        'labels':   ['ALL',      'A->C',         'C->A',         'A->W',         'W->A'],
    },
    'lagper': {
        'name': 'LAGPeR',
        'protocols': ['lagper_a2g', 'lagper_g2a', 'lagper_g2ag'],
        'labels':   ['A->G',       'G->A',       'G->A+G'],
    },
}

def evaluate_dataset(cfg, model, logger, dataset_key):
    """Run all protocols for a dataset and log results."""
    info = EVAL_PROTOCOLS[dataset_key]
    original = cfg.DATASETS.NAMES
    results = []

    for proto, label in zip(info['protocols'], info['labels']):
        logger.info(f"Testing {label} protocol...")
        cfg.defrost()
        cfg.DATASETS.NAMES = proto
        cfg.freeze()
        _, _, _, val_loader, num_query, _, _ = make_dataloader(cfg)
        rank_1, rank_5, mAP, mINP = do_inference(cfg, model, val_loader, num_query)
        results.append((rank_1, mAP, mINP))

    logger.info(f"\n===== {info['name']} Dataset Results Summary =====")
    for label, (r1, mAP, mINP) in zip(info['labels'], results):
        logger.info(f"Protocol {label}: Rank-1={r1*100:.2f}%, mAP={mAP*100:.2f}%, mINP={mINP*100:.2f}%")

    cfg.defrost()
    cfg.DATASETS.NAMES = original
    cfg.freeze()
