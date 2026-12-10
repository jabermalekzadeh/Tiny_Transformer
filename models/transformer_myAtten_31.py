import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class Linear_fft(nn.Module):
    def __init__(self, n_Tok, out_features):
        super().__init__()

        self.out_features = out_features

        self.W_real = nn.Parameter(torch.empty(n_Tok, out_features))
        # self.W_imag = nn.Parameter(torch.empty(n_Tok, out_features))

        self.reset_parameters()

    def reset_parameters(self):
        # Xavier-like scaling per real/imag parts
        bound = 1.0 / math.sqrt(self.out_features)
        nn.init.uniform_(self.W_real, -bound, bound)
        # nn.init.uniform_(self.W_imag, -bound, bound)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        Nfft = 2*C

        # W = torch.complex(self.W_real, self.W_imag)
        w = self.W_real

        # pad along time dimension (dim=1), right side only
        x_pad  = F.pad(x,  (0, Nfft - C))   # (B, Nfft, C)
        w_pad = F.pad(w, (0,  Nfft - C))  # (Nfft, C)
        # w_pad = w

  

        # real FFT along time (dim=1 for x, dim=0 for h1_pad since it’s (Nfft, C))
        X = torch.fft.rfft(x_pad,  dim=-1)        # (B, Nfft//2+1, C)
        W = torch.fft.rfft(w_pad, dim=-1)        # (Nfft//2+1, C)

        # broadcast multiply (batch dimension broadcasts)
        Yspec = X * W.unsqueeze(0)                # (B, K, C) * (1, K, C) -> (B, K, C)

        # inverse real FFT, keep first T samples (your y[k] = sum_{i=0}^k h[i] T[k-i])
        Y_full = torch.fft.irfft(Yspec, n=Nfft, dim=-1)   # (B, Nfft, C)
        output = Y_full[:, :T, :C]                        # (B, T, C)
  
        return output

class CausalLinear_fft(nn.Module):
    def __init__(self, n_Tok, d_mdl):
        super().__init__()

        self.d_mdl = d_mdl

        self.h1 = nn.Parameter(torch.empty(n_Tok, d_mdl))

        self.reset_parameters()

    def reset_parameters(self):
        # Xavier-like scaling per real/imag parts
        bound = 1.0 / math.sqrt(self.d_mdl)
        nn.init.uniform_(self.h1, -bound, bound)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        Nfft = 2*T

        # pad along time dimension (dim=1), right side only
        x_pad  = F.pad(x,  (0, 0, 0, Nfft - T))   # (B, Nfft, C)
        h1_pad = F.pad(self.h1, (0, 0, 0, Nfft - T))  # (Nfft, C)
  

        # real FFT along time (dim=1 for x, dim=0 for h1_pad since it’s (Nfft, C))
        X  = torch.fft.rfft(x_pad,  dim=1)        # (B, Nfft//2+1, C)
        H1 = torch.fft.rfft(h1_pad, dim=0)        # (Nfft//2+1, C)

        # broadcast multiply (batch dimension broadcasts)
        Yspec = X * H1.unsqueeze(0)               # (B, K, C) * (1, K, C) -> (B, K, C)

        # inverse real FFT, keep first T samples (your y[k] = sum_{i=0}^k h[i] T[k-i])
        Y_full = torch.fft.irfft(Yspec, n=Nfft, dim=1)   # (B, Nfft, C)
        output = Y_full[:, :T, :]                        # (B, T, C)
  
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
        self.cl = CausalLinear_fft(n_Tok, d_mdl)
        self.drop = nn.Dropout(dropout)
        
        self.linOutfft = Linear_fft(n_Tok,d_mdl)
        self.linOut = nn.Linear(d_mdl,d_mdl, bias=False)
        self.proj_drop = nn.Dropout(dropout)
    
    def forward(self,x):
        B, T, C = x.shape
        # x = x.transpose(1,2)

        output = self.cl(x)
        output = self.drop(output)

        # output = output.transpose(1,2).contiguous().view(B,T,C)
        output = self.linOutfft(output)
        output = self.linOut(output)
        return self.proj_drop(output)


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




class MyMultiTrans_31(nn.Module):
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