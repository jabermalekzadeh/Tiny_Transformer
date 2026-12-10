
import torch
import torch.nn as nn
import torch.nn.functional as F
from models import MultiHeadLinear


class EmbedNew(nn.Module):
    def __init__(self, n_vocb , d_mdl , n_Tok):
        super().__init__()
        self.embed = nn.Embedding(n_vocb, d_mdl)
        self.post = nn.Parameter(torch.randn(n_Tok, d_mdl))
    def forward(self,x):
        B, T = x.shape
        h = self.embed(x) + self.post[:T]
        return h
    


class NewAlgorithm(nn.Module):
    def __init__(self , d_mdl, n_Tok, ffn_size, n_heads):
        super().__init__()
        self.d_mdl = d_mdl
        
        self.linear1 = nn.Linear(d_mdl, d_mdl)
        # self.soft = nn.Softplus()
        self.multi_linear = MultiHeadLinear(d_mdl, n_Tok, n_heads)
        # self.lin1 = nn.LayerNorm(d_mdl)
        self.lin2 = nn.LayerNorm(d_mdl)


        self.ffn = nn.Sequential(
            nn.Linear(d_mdl,ffn_size),
            nn.ReLU(),
            nn.Linear(ffn_size, d_mdl)
        )
        self.lin3 = nn.LayerNorm(d_mdl)


    def forward(self, x):

        h = self.linear1(x)
        # h = self.soft(h)

        # h = torch.log(h)
        h1 = self.multi_linear(h)
        # h1 = self.lin1(h+h1)
        # h1 = torch.exp(h1)
        # h1 = F.softmax(h1, dim=2)
        h1 = self.lin2(h1+x)

        h2 = self.ffn(h1)
        h2 = self.lin3(h1+h2)
        return h2


class MultiTransNew(nn.Module):
    def __init__(self, n_vocb , d_mdl , n_Tok , ffn_size, n_heads, n_layer):
        super().__init__()
        self.n_layer = n_layer
        self.layers = nn.ModuleList(
            NewAlgorithm(d_mdl , n_Tok , ffn_size, n_heads) for _ in range(n_layer)
        )
        self.head = nn.Linear(d_mdl, n_vocb)
    def forward(self,x):
        for i in range(self.n_layer):
            x = self.layers[i](x)
        output = self.head(x)
        return output