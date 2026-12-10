
from transformers import GPT2Tokenizer
import re 
import torch
from torch.utils.data import Dataset

class DataToPairs():
    """
    Converts a Hugging Face dataset into tokenized input/target pairs
    for causal language modeling (like GPT).
    """
    # def __init__(self,data, max_lines, block_size, group_token):
    def __init__(self,data, max_lines, block_size):
        self.max_lines = max_lines
        # self.gt = group_token
        self.data = data
        self.block_size = block_size
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token 
        self.vocab_size = self.tokenizer.vocab_size
    
    
    def clean(self, text):
        text = text.strip()
        if text.startswith("="): return ""              # remove headers
        text = re.sub(r"\s+", " ", text)                # normalize spaces
        text = re.sub(r"[^\x00-\x7F]+", "", text)       # remove non-ASCII
        return text
    
    def token_block(self, text):
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_id is None:
            raise ValueError("tokenizer.eos_token_id is None; set an EOS token or remove EOS insertion.")
        token_id = []
        for line in text:
            token_id.extend(self.tokenizer.encode(line, add_special_tokens=False))
            # token_id.append(eos_id)       

        pairs = []
        for i in range(0, len(token_id)-self.block_size, self.block_size):
            x = token_id[i:i+self.block_size]
            y = token_id[i+1:i+self.block_size+1]
            # y = token_id[i+self.gt:i+self.block_size+self.gt]
            pairs.append((x,y))
        return pairs
    
    def pairs_for_split(self, split):
        cleaned = [self.clean(row["text"]) for row in self.data[split]]
        return self.token_block(text for text in cleaned if text)

    def extract(self):
        return self.pairs_for_split("train"), self.pairs_for_split("test"), self.vocab_size
    
    def decode(self, ids):
        return self.tokenizer.decode(ids)
    
class PairDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs
    def __len__(self):
        return len(self.pairs)
    def __getitem__(self, idx):
        x, y = self.pairs[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)
   







