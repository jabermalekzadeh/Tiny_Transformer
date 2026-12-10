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
        self.linK = nn.Linear(d_mdl,d_mdl, bias=False)
        self.linQ = nn.Linear(d_mdl,d_mdl, bias=False)
        self.linV = nn.Linear(d_mdl,d_mdl, bias=False)
        self.clk = CausalLinear(n_Tok, bias=False, include_self=True)
        self.clq = CausalLinear(n_Tok, bias=False, include_self=True)
        self.clv = CausalLinear(n_Tok, bias=False, include_self=True)
        self.dropk = nn.Dropout(dropout)
        self.dropq = nn.Dropout(dropout)
        self.dropv = nn.Dropout(dropout)
        self.linOut = nn.Linear(d_mdl,d_mdl, bias=False)
        self.proj_drop = nn.Dropout(dropout)
    
    def forward(self,x):
        B, T, C = x.shape
        K = self.linK(x)
        Q = self.linQ(x)
        V = self.linV(x)

        K = K.transpose(1,2)
        Q = Q.transpose(1,2)
        V = V.transpose(1,2)

        K = self.clk(K)
        Q = self.clq(Q)
        V = self.clv(V)

        K = self.dropk(K)
        Q = self.dropq(Q)
        V = self.dropv(V)

        output = K + K*Q + K*Q*V

        output = output.transpose(1,2).contiguous().view(B,T,C)
        output = self.linOut(output)
        return self.proj_drop(output)


class MyTinyTrns(nn.Module):
    def __init__(self, d_mdl , n_Tok , ffn_size, n_heads, dropout):
        super().__init__()
        self.n_Tok = n_Tok

        self.lin0 = nn.LayerNorm(d_mdl)
        self.ffn0 = nn.Sequential(
            nn.Linear(d_mdl,ffn_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_size,d_mdl),
            nn.Dropout(dropout),
        )

        self.lin1 = nn.LayerNorm(d_mdl)
        self.attn0 = MyMultiHeadAttention(n_Tok,d_mdl, n_heads, dropout)

        self.lin2 = nn.LayerNorm(d_mdl)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_mdl,ffn_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_size,d_mdl),
            nn.Dropout(dropout),
        )

        self.lin3 = nn.LayerNorm(d_mdl)
        self.attn1 = MyMultiHeadAttention(n_Tok,d_mdl, n_heads, dropout)

        
        
    def forward(self, x):
        B, T, _ = x.shape
        
        x0 = x + self.attn0(self.lin1(x))
        x1 = x0 + self.ffn0(self.lin0(x0))
        
        x2 = x1 + self.attn1(self.lin3(x1))
        x3 = x2 + self.ffn1(self.lin2(x2))
        
        # h0= self.attn(x, attn_mask = attn_mask)
        # h = self.lin1(x+h0)
        # h2 = self.ffn(h)
        # h = self.lin2(h2+h)       
        return x3




class MyMultiTrans_32(nn.Module):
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