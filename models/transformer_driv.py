import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class DrivEmbed(nn.Module):
    def __init__(self, n_vocb , d_mdl , n_Tok):
        super().__init__()
        self.embed = nn.Embedding(n_vocb, d_mdl)
        self.post = nn.Parameter(torch.randn(n_Tok, d_mdl))
    def forward(self,x):
        B, T = x.shape
        h = self.embed(x) + self.post[:T]
        return h


        

class DrivTinyTrns(nn.Module):
    def __init__(self, d_mdl , n_Tok , ffn_size, n_heads):
        super().__init__()
        self.n_Tok = n_Tok
        self.attn = nn.MultiheadAttention(d_mdl, num_heads= n_heads, batch_first= True)
        self.ffn = nn.Sequential(
            nn.Linear(d_mdl,ffn_size),
            nn.ReLU(),
            nn.Linear(ffn_size,d_mdl)
        )
        self.lin1 = nn.LayerNorm(d_mdl)
        self.lin2 = nn.LayerNorm(d_mdl)
    def forward(self, x):
        x0 = x.clone()
        # Assume tokens has shape (B, T, d_model)
        diff = x[:, 1:, :] - x[:, :-1, :]
        # Pad a zero at the beginning
        diff_padded = F.pad(diff, (0, 0, 1, 0))  # Pad one row at dim=1 (T axis)
        # Now diff_padded has shape (B, T, d_model)
        x = diff_padded

        attn_mask = torch.triu(torch.ones(self.n_Tok,self.n_Tok),1).bool().to(x.device)
        h0,_ = self.attn(x,x,x, attn_mask = attn_mask)
        h = self.lin1(x0+h0)
        h2 = self.ffn(h)
        h = self.lin2(h2+h)       
        return h




class DrivMultiTrans(nn.Module):
    def __init__(self, n_vocb , d_mdl , n_Tok , ffn_size, n_heads, n_layer):
        super().__init__()
        self.n_layer = n_layer
        self.layers = nn.ModuleList(
            DrivTinyTrns(d_mdl , n_Tok , ffn_size, n_heads) for _ in range(n_layer)
        )
        self.head = nn.Linear(d_mdl, n_vocb)
    def forward(self,x):
        for i in range(self.n_layer):
            x = self.layers[i](x)
        output = self.head(x)
        return output