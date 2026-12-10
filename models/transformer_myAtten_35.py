import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CausalLinear_2Dfft(nn.Module):
    def __init__(self, n_Tok, d_mdl):
        super().__init__()

        self.d_mdl = d_mdl
        self.n_Tok = n_Tok

        self.h1 = nn.Parameter(torch.empty(n_Tok))
        self.g1 = nn.Parameter(torch.empty(d_mdl))

        self.reset_parameters()

    def reset_parameters(self):
        # Xavier-like scaling per real/imag parts
        boundh = 1.0 / math.sqrt(self.n_Tok)
        boundg = 1.0 / math.sqrt(self.d_mdl)
        nn.init.uniform_(self.h1, -boundh, boundh)
        nn.init.uniform_(self.g1, -boundg, boundg)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:

        causal_T: bool = True 
        centered_C: bool = True
        B, T, C = x.shape
        K = torch.outer(self.h1, self.g1)
        Lt, Lc = K.shape

        # linear-conv target sizes
        Nt = T + Lt - 1
        Nc = C + Lc - 1

        # zero-pad inputs and kernel to linear-conv sizes
        x_pad = F.pad(x, (0, Nc - C, 0, Nt - T))              # (B, Nt, Nc)
        K_pad = F.pad(K, (0, Nc - Lc, 0, Nt - Lt))            # (Nt, Nc)

        # 2-D real FFTs
        X  = torch.fft.rfft2(x_pad)                           # (B, Nt//2+1, Nc//2+1)
        FK = torch.fft.rfft2(K_pad)                           # (   Nt//2+1, Nc//2+1)

        # multiply in freq, IFFT back to linear domain
        Y_full = torch.fft.irfft2(X * FK, s=(Nt, Nc))         # (B, Nt, Nc)

        # crop to "same" with desired alignment
        t_start = 0 if causal_T else (Lt - 1) // 2
        c_start = (Lc - 1) // 2 if centered_C else 0

        output = Y_full[:, t_start:t_start + T, c_start:c_start + C]
  
        return output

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
        self.cl = CausalLinear_2Dfft(n_Tok, d_mdl)
        self.drop = nn.Dropout(dropout)
        # self.linOut = nn.Linear(d_mdl,d_mdl, bias=False)
        # self.proj_drop = nn.Dropout(dropout)
    
    def forward(self,x):
        B, T, C = x.shape
        # x = x.transpose(1,2)

        output = self.cl(x)
        output = self.drop(output)

        # output = output.transpose(1,2).contiguous().view(B,T,C)
        # output = self.linOut(output)
        return output


class MyTinyTrns(nn.Module):
    def __init__(self, d_mdl , n_Tok , ffn_size, n_heads, dropout):
        super().__init__()
        self.n_Tok = n_Tok

        
        # self.lin00 = nn.LayerNorm(d_mdl)
        # self.ffn00 = nn.Sequential(
        #     nn.Linear(d_mdl,ffn_size),
        #     nn.GELU(),
        #     nn.Dropout(dropout),
        #     nn.Linear(ffn_size,d_mdl),
        #     nn.Dropout(dropout),
        # )

        self.lin0 = nn.LayerNorm(d_mdl)
        self.attn0 = MyMultiHeadAttention(n_Tok,d_mdl, n_heads, dropout)

        self.lin1 = nn.LayerNorm(d_mdl)
        self.ffn0 = nn.Sequential(
            nn.Linear(d_mdl,ffn_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_size,d_mdl),
            nn.Dropout(dropout),
        )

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
        # x = x + self.ffn00(self.lin00(x))
        x0 = x + self.attn0(self.lin0(x))
        x1 = x0 + self.ffn0(self.lin1(x0))
        
        x2 = x1 + self.attn1(self.lin2(x1))
        x3 = x2 + self.ffn1(self.lin3(x2))
        
        # h0= self.attn(x, attn_mask = attn_mask)
        # h = self.lin1(x+h0)
        # h2 = self.ffn(h)
        # h = self.lin2(h2+h)       
        return x3




class MyMultiTrans_35(nn.Module):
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