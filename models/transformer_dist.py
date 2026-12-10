import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class DistEmbed(nn.Module):
    def __init__(self, n_vocb , d_mdl , n_Tok):
        super().__init__()
        self.embed = nn.Embedding(n_vocb, d_mdl)
        self.post = nn.Parameter(torch.randn(n_Tok, d_mdl))
    def forward(self,x):
        B, T = x.shape
        h = self.embed(x) + self.post[:T]
        return h

class DistMultiHeadAttention(nn.Module):
    def __init__(self, d_mdl, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_mdl//n_heads
        self.linK = nn.Linear(d_mdl, d_mdl)
        self.linQ = nn.Linear(d_mdl, d_mdl)
        self.linV = nn.Linear(d_mdl, d_mdl)
        self.linOut = nn.Linear(d_mdl,d_mdl)
    
    def forward(self,x, attn_mask = None):
        B, T, C = x.shape

        Q = self.linQ(x)
        K = self.linK(x)
        V = self.linV(x)
        def split_heads(x):
            return x.view(B,T,self.n_heads,self.d_head).transpose(1,2)
        Q = split_heads(Q)
        K = split_heads(K)
        V = split_heads(V)

        Q_norm = (Q**2).sum(dim = -1, keepdim = True)
        K_norm = (K**2).sum(dim = -1, keepdim = True)
        dist_matrix = Q_norm + K_norm.transpose(-2,-1) -2*torch.matmul(Q, K.transpose(-2,-1))
        
        scores = -dist_matrix

        # scores = scores/math.sqrt(self.d_head)

        if attn_mask is not None:
            attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            scores = scores.masked_fill(attn_mask, float('-inf'))

        # weights = F.softmax(scores, dim = -1)
        sigma = 1
        rbf = torch.exp(scores / (2 * sigma ** 2))
        weights = rbf
        output = torch.matmul(weights, V)
        output = output.transpose(1,2).contiguous().view(B,T,C)
        output = self.linOut(output)
        return output, weights

        


class DistTinyTrns(nn.Module):
    def __init__(self, d_mdl , n_Tok , ffn_size, n_heads):
        super().__init__()
        self.n_Tok = n_Tok
        self.attn = DistMultiHeadAttention(d_mdl, n_heads)
        self.ffn = nn.Sequential(
            nn.Linear(d_mdl,ffn_size),
            nn.ReLU(),
            nn.Linear(ffn_size,d_mdl)
        )
        self.lin1 = nn.LayerNorm(d_mdl)
        self.lin2 = nn.LayerNorm(d_mdl)
    def forward(self, x):
        attn_mask = torch.triu(torch.ones(self.n_Tok,self.n_Tok),1).bool().to(x.device)
        h0,_ = self.attn(x, attn_mask = attn_mask)
        h = self.lin1(x+h0)
        h2 = self.ffn(h)
        h = self.lin2(h2+h)       
        return h




class DistMultiTrans(nn.Module):
    def __init__(self, n_vocb , d_mdl , n_Tok , ffn_size, n_heads, n_layer):
        super().__init__()
        self.n_layer = n_layer
        self.layers = nn.ModuleList(
            DistTinyTrns(d_mdl , n_Tok , ffn_size, n_heads) for _ in range(n_layer)
        )
        self.head = nn.Linear(d_mdl, n_vocb)
    def forward(self,x):
        for i in range(self.n_layer):
            x = self.layers[i](x)
        output = self.head(x)
        return output