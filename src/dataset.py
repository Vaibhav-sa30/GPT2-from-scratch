import torch 
from torch.utils.data import Dataset

class GPT2Dataset(Dataset):
    def __init__(self, token_ids, max_length):
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.max_length = max_length

    def __len__(self):
        return len(self.token_ids) - self.max_length

    def __getitem__(self, idx):
        chunk = self.token_ids[idx : idx + self.max_length + 1]

        input_ids = chunk[:-1]
        target_ids = chunk[1:]

        return input_ids, target_ids
