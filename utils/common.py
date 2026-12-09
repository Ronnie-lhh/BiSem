import random

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def flatten_batch_frames(batch):
    return batch.reshape(-1, *batch.shape[-3:])


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def unwrap_model(model):
    if isinstance(model, (torch.nn.DataParallel, DDP)):
        return model.module
    return model


def distributed_mean(values, device):
    total = torch.tensor([sum(values), len(values)], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
    return (total[0] / total[1]).item()
