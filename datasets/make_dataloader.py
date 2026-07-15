import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

from .bases import ImageDataset
from timm.data.random_erasing import RandomErasing
from .sampler import RandomIdentitySampler
from .sampler_ddp import RandomIdentitySampler_DDP

from .cargo import Cargo, CargoGG, CargoAA, CargoAG
from .agreidv1 import AG_ReID, AG_ReID_A2G, AG_ReID_G2A
from .agreidv2 import AG_ReID_v2, AG_ReID_v2_A2C, AG_ReID_v2_C2A, AG_ReID_v2_A2W, AG_ReID_v2_W2A
from .lagper import LAGPeR, LAGPeR_A2G, LAGPeR_G2A, LAGPeR_G2AG

__factory = {
    'cargo': Cargo,
    'cargo_gg': CargoGG,
    'cargo_aa': CargoAA,
    'cargo_ag': CargoAG,

    'agreidv1': AG_ReID,
    'agreidv1_a2g': AG_ReID_A2G,
    'agreidv1_g2a': AG_ReID_G2A,

    'agreidv2': AG_ReID_v2,
    'agreidv2_a2c': AG_ReID_v2_A2C,
    'agreidv2_c2a': AG_ReID_v2_C2A,
    'agreidv2_a2w': AG_ReID_v2_A2W,
    'agreidv2_w2a': AG_ReID_v2_W2A,

    'lagper': LAGPeR,
    'lagper_a2g': LAGPeR_A2G,
    'lagper_g2a': LAGPeR_G2A,
    'lagper_g2ag': LAGPeR_G2AG,
}

def train_collate_fn(batch):
    imgs, pids, camids, viewids, _ = zip(*batch)
    pids = torch.tensor(pids, dtype=torch.int64)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, viewids

def val_collate_fn(batch):
    imgs, pids, camids, viewids, img_paths = zip(*batch)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids_batch = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, camids_batch, viewids, img_paths

def make_dataloader(cfg):
    train_transforms = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=3),
        T.RandomHorizontalFlip(p=cfg.INPUT.PROB),
        T.Pad(cfg.INPUT.PADDING),
        T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
        RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel',
                      max_count=1, device='cpu'),
    ])

    val_transforms = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
    ])

    num_workers = cfg.DATALOADER.NUM_WORKERS
    batch_size = cfg.SOLVER.IMS_PER_BATCH

    dataset = __factory[cfg.DATASETS.NAMES](root=cfg.DATASETS.ROOT_DIR)
    train_set = ImageDataset(dataset.train, train_transforms)
    train_set_normal = ImageDataset(dataset.train, val_transforms)
    num_classes = dataset.num_train_pids
    view_num = dataset.num_train_vids

    train_loader = DataLoader(
        train_set, batch_size=batch_size,
        sampler=RandomIdentitySampler(
            dataset.train, batch_size, cfg.DATALOADER.NUM_INSTANCE
        ),
        num_workers=num_workers, collate_fn=train_collate_fn,
    )

    # ---- val loader ----
    val_set = ImageDataset(dataset.query + dataset.gallery, val_transforms)
    val_loader = DataLoader(
        val_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False,
        num_workers=num_workers, collate_fn=val_collate_fn,
    )

    # ---- auxiliary loaders (kept for interface compatibility) ----
    train_loader_normal = DataLoader(
        train_set_normal, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=train_collate_fn,
    )

    # Return signature preserved for test.py compatibility:
    #   (train_loader, dummy_stage2, dummy_stage1, val_loader, num_query, num_classes, view_num)
    return (train_loader, None, train_loader_normal,
            val_loader, len(dataset.query), num_classes, view_num)
