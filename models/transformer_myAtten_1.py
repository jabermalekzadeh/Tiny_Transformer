import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ComplexFilter(nn.Module):
    def __init__(self, n_Tok, d_mdl):
        super().__init__()

        self.d_mdl = d_mdl

        self.W1_real = nn.Parameter(torch.empty(n_Tok, d_mdl))

        self.W2_real = nn.Parameter(torch.empty(n_Tok, d_mdl))

        self.W3_real = nn.Parameter(torch.empty(n_Tok, d_mdl))

        self.W4_real = nn.Parameter(torch.empty(n_Tok, d_mdl))


        self.reset_parameters()

    def reset_parameters(self):
        # Xavier-like scaling per real/imag parts
        bound = 1.0 / math.sqrt(self.d_mdl)
        nn.init.uniform_(self.W1_real, -bound, bound)

        nn.init.uniform_(self.W2_real, -bound, bound)

        nn.init.uniform_(self.W3_real, -bound, bound)

        nn.init.uniform_(self.W4_real, -bound, bound)

    
    def forward(self, x: torch.Tensor) -> torch.Tensor:

        Wc1 = self.W1_real
        Wc2 = self.W2_real
        Wc3 = self.W3_real
        Wc4 = self.W4_real

        output = x*Wc1.unsqueeze(0) + x*Wc2.unsqueeze(0) + x*Wc3.unsqueeze(0) + x*Wc4.unsqueeze(0)
        return output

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
    def __init__(self, d_mdl, n_heads, dropout, n_Tok):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_mdl//n_heads
        self.linK = nn.Linear(d_mdl, d_mdl, bias=False)
        self.linQ = nn.Linear(d_mdl, d_mdl, bias=False)
        self.linV = nn.Linear(d_mdl, d_mdl, bias=False)

        self.FilK = ComplexFilter(n_Tok, d_mdl)
        self.FilQ = ComplexFilter(n_Tok, d_mdl)
        self.FilV = ComplexFilter(n_Tok, d_mdl)

        self.linOut = nn.Linear(d_mdl,d_mdl, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
    
    def forward(self,x, attn_mask = None):
        B, T, C = x.shape

        Q = self.linQ(x)
        K = self.linK(x)
        V = self.linV(x)

        K = self.FilK(K)
        Q = self.FilQ(Q)
        V = self.FilV(V)

        def split_heads(x):
            return x.view(B,T,self.n_heads,self.d_head).transpose(1,2)
        Q = split_heads(Q)
        K = split_heads(K)
        V = split_heads(V)

        scores = torch.matmul(Q, K.transpose(-2,-1))
        scores = scores/math.sqrt(self.d_head)

        if attn_mask is not None:
            attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            scores = scores.masked_fill(attn_mask, float('-inf'))

        weights = F.softmax(scores, dim = -1)
        weights = self.attn_drop(weights)
        output = torch.matmul(weights, V)
        output = output.transpose(1,2).contiguous().view(B,T,C)
        output = self.linOut(output)
        return self.proj_drop(output)

        


class MyTinyTrns(nn.Module):
    def __init__(self, d_mdl , n_Tok , ffn_size, n_heads, dropout):
        super().__init__()
        self.n_Tok = n_Tok
        self.lin1 = nn.LayerNorm(d_mdl)
        self.attn = MyMultiHeadAttention(d_mdl, n_heads, dropout, n_Tok)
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




class MyMultiTrans_1(nn.Module):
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