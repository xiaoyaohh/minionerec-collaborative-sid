# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
import ast
import torch
from torch.utils.data import Dataset


def build_sasrec_inputs(rows, n_items, max_length=10):
    pad_id = n_items
    history = []
    lengths = []
    targets = []
    for row in rows:
        history_ids = ast.literal_eval(row["history_item_id"])
        target_id = int(row["item_id"])
        length = len(history_ids)
        if length == 0:
            raise ValueError("history_item_id 不能为空")
        elif length >= max_length:
            history_ids = history_ids[-max_length:]
            lengths.append(max_length)
        else:
            history_ids = history_ids + [pad_id] * (max_length - length)
            lengths.append(length)
        history.append(history_ids)
        targets.append(target_id)
    history = torch.tensor(history, dtype=torch.long)
    lengths = torch.tensor(lengths, dtype=torch.long)
    targets = torch.tensor(targets, dtype=torch.long)
    return {
        "history": history,
        "lengths": lengths,
        "targets": targets,
    }

class SASRecDataset(Dataset):
    def __init__(self, inputs):
        self.history = inputs["history"]
        self.lengths = inputs["lengths"]
        self.targets = inputs["targets"]

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, index):
        return {
            "history": self.history[index],
            "lengths": self.lengths[index],
            "targets": self.targets[index],
        }
