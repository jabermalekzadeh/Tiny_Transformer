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

class Memory(nn.Module):
    def __init__(self,n_Tok, d_mdl, n_heads, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_mdl//n_heads
        self.linIn = nn.Linear(d_mdl,d_mdl, bias=False)
        self.cl = CausalLinear(n_Tok, bias=False, include_self=True)
        self.proj_drop = nn.Dropout(dropout)
    
    def forward(self,x):
        B, T, C = x.shape

        x = self.linIn(x)
        x = x.transpose(1,2)
        output = self.cl(x)
        output = output.transpose(1,2).contiguous().view(B,T,C)

        return self.proj_drop(output)


class MyTinyTrns(nn.Module):
    def __init__(self, d_mdl , n_Tok , ffn_size, n_heads, dropout):
        super().__init__()
        self.n_Tok = n_Tok

        self.lN11 = nn.LayerNorm(d_mdl)
        self.Mem11 = Memory(n_Tok,d_mdl, n_heads, dropout)
        self.lN12 = nn.LayerNorm(ffn_size)
        self.ffn11 = nn.Sequential(
            nn.Linear(ffn_size,ffn_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_size,d_mdl),
            nn.Dropout(dropout),
        )

        self.Mem12 = Memory(n_Tok,d_mdl, n_heads, dropout)
        self.lN12 = nn.LayerNorm(ffn_size)
        self.ffn11 = nn.Sequential(
            nn.Linear(ffn_size,ffn_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_size,d_mdl),
            nn.Dropout(dropout),
        )
        
        self.Mem13 = Memory(n_Tok,d_mdl, n_heads, dropout)
        self.Mem14 = Memory(n_Tok,d_mdl, n_heads, dropout)

        self.lN12 = nn.LayerNorm(ffn_size)
        self.ffn11 = nn.Sequential(
            nn.Linear(ffn_size,ffn_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_size,d_mdl),
            nn.Dropout(dropout),
        )
        
        self.lN21 = nn.LayerNorm(d_mdl)
        self.Mem21 = Memory(n_Tok,d_mdl, n_heads, dropout)
        self.Mem22 = Memory(n_Tok,d_mdl, n_heads, dropout)
        self.Mem23 = Memory(n_Tok,d_mdl, n_heads, dropout)
        self.Mem24 = Memory(n_Tok,d_mdl, n_heads, dropout)

        self.lN22 = nn.LayerNorm(ffn_size)
        self.ffn21 = nn.Sequential(
            nn.Linear(ffn_size,ffn_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_size,d_mdl),
            nn.Dropout(dropout),
        )


        
        
    def forward(self, x):
        B, T, _ = x.shape
        
        x10 = self.lN11(x)
        x11 = x + self.Mem11(x10)
        x12 = x + self.Mem12(x10)
        x13 = x + self.Mem13(x10)
        x14 = x + self.Mem14(x10)
        x1t = torch.cat([x11, x12, x13, x14], dim=-1)
        x1t = self.lN12(x1t)
        x = x + self.ffn11(x1t)

        x20 = self.lN21(x)
        x21 = x + self.Mem21(x20)
        x22 = x + self.Mem22(x20)
        x23 = x + self.Mem23(x20)
        x24 = x + self.Mem24(x20)
        x2t = torch.cat([x21, x22, x23, x24], dim=-1)
        x2t = self.lN22(x2t)
        x = x + self.ffn21(x2t)

        return x



class MyMultiTrans_23(nn.Module):
    def __init__(self, n_vocb , d_mdl , n_Tok , ffn_size, n_heads, n_layer, dropout):
        super().__init__()
        self.n_layer = n_layer
        self.embed = MyEmbed(n_vocb, d_mdl, n_Tok, dropout)
        self.layers = nn.ModuleList(
            MyTinyTrns(d_mdl , n_Tok , ffn_size, n_heads, dropout) for _ in range(n_layer)
        )
        # self.head = nn.Linear(d_mdl, n_vocb, bias=False)
        self.lN = nn.LayerNorm(d_mdl)
        self.head = nn.Linear(d_mdl, n_vocb)
    def forward(self,x):
        h = self.embed(x)
        for block in self.layers:
            h = block(h)
        h = self.lN(h)
        output = self.head(h)
        return output