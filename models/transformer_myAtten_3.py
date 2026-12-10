import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CausalLinear(nn.Linear):
    def __init__(self, N, bias=False, include_self=True):
        super().__init__(N, N, bias=bias)
        # mask[i, j] == 1 means y_i can use x_j
        if include_self:
            mask = torch.tril(torch.ones(N, N))            # j <= i
        else:
            mask = torch.tril(torch.ones(N, N), diagonal=-1)  # j < i (previous only)
        self.register_buffer("mask", mask)

    def forward(self, x):
        # F.linear uses weight of shape (out, in), so mask matches weight
        return F.linear(x, self.weight * self.mask, self.bias)
    

class MyEmbed(nn.Module):
    def __init__(self, n_vocb , d_mdl , n_Tok, dropout):
        super().__init__()
        self.embed = nn.Embedding(n_vocb, d_mdl)
        self.post = nn.Parameter(torch.randn(n_Tok, d_mdl))
        self.drop  = nn.Dropout(dropout)
    def forward(self,x):
        B, T = x.shape
        h = self.embed(x) + self.post[:T]
        return self.drop(h)

class MyMultiHeadAttention(nn.Module):
    def __init__(self,n_Tok, d_mdl, n_heads, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_mdl//n_heads
        self.linK = CausalLinear(n_Tok, bias=False, include_self=True)
        self.linQ = CausalLinear(n_Tok, bias=False, include_self=True)
        self.linV = CausalLinear(n_Tok, bias=False, include_self=True)
        self.linV2 = CausalLinear(n_Tok, bias=False, include_self=True)
        self.linV3 = CausalLinear(n_Tok, bias=False, include_self=True)
        self.linOut = nn.Linear(d_mdl,d_mdl, bias=False)
        # self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
    
    def forward(self,x, attn_mask = None):
        B, T, C = x.shape
        x = x.transpose(1,2)

        Q = self.linQ(x)
        K = self.linK(x)
        V = self.linV(x)
        V2 = self.linV2(x)
        V3 = self.linV3(x)
        # def split_heads(x):
        #     return x.view(B,T,self.n_heads,self.d_head).transpose(1,2)
        # Q = split_heads(Q)
        # K = split_heads(K)
        # V = split_heads(V)
        # V2 = split_heads(V2)
        # V3 = split_heads(V3)


        # scores = torch.matmul(Q, K.transpose(-2,-1))
        # scores = scores/math.sqrt(self.d_head)

        # if attn_mask is not None:
        #     attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
        #     scores = scores.masked_fill(attn_mask, float('-inf'))

        # weights = F.softmax(scores, dim = -1)
        # weights = self.attn_drop(weights)
        # Vw = F.softmax(V, dim = -1)

        output = Q + V*K + V*V2*V3

        
        # output = torch.matmul(weights, Vt)
        output = output.transpose(1,2).contiguous().view(B,T,C)
        output = self.linOut(output)
        return self.proj_drop(output)

        


class MyTinyTrns(nn.Module):
    def __init__(self, d_mdl , n_Tok , ffn_size, n_heads, dropout):
        super().__init__()
        self.n_Tok = n_Tok
        self.lin1 = nn.LayerNorm(d_mdl)
        self.attn = MyMultiHeadAttention(n_Tok, d_mdl, n_heads, dropout)
        self.lin2 = nn.LayerNorm(d_mdl)
        self.ffn = nn.Sequential(
            nn.Linear(d_mdl,ffn_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_size,d_mdl),
            nn.Dropout(dropout),
        )
        # Build once and reuse
        mask = torch.triu(torch.ones(n_Tok, n_Tok), 1).bool()
        self.register_buffer("causal_mask", mask, persistent=False)
        
        
    def forward(self, x):
        B, T, _ = x.shape
        attn_mask = self.causal_mask[:T, :T]             # <- slice to T
        x = x + self.attn(self.lin1(x), attn_mask=attn_mask)
        x = x + self.ffn(self.lin2(x))
      
        # h0= self.attn(x, attn_mask = attn_mask)
        # h = self.lin1(x+h0)
        # h2 = self.ffn(h)
        # h = self.lin2(h2+h)       
        return x




class MyMultiTrans_3(nn.Module):
    def __init__(self, n_vocb , d_mdl , n_Tok , ffn_size, n_heads, n_layer, dropout):
        super().__init__()
        self.n_layer = n_layer
        self.embed = MyEmbed(n_vocb, d_mdl, n_Tok, dropout)
        self.layers = nn.ModuleList(
            MyTinyTrns(d_mdl , n_Tok , ffn_size, n_heads, dropout) for _ in range(n_layer)
        )
        # self.head = nn.Linear(d_mdl, n_vocb, bias=False)
        self.ln_f = nn.LayerNorm(d_mdl)
        self.head = nn.Linear(d_mdl, n_vocb)
    def forward(self,x):
        h = self.embed(x)
        for block in self.layers:
            h = block(h)
        h = self.ln_f(h)
        output = self.head(h)
        return output