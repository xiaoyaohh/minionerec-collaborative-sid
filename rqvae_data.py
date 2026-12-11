# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
import torch
from torch.utils.data import Dataset


class RQVAEDataset(Dataset):
    def __init__(self, features):
        self.features = features

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, index):
        # 返回商品编号，以及对应的内容向量。
        index_features = torch.tensor(self.features[index],dtype=torch.float32)
        return {
            "item_id": index,
            "features": index_features,
        }
