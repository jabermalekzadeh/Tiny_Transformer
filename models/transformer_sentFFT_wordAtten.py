import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ---------- Complex building blocks ----------

# In this code we use complex embeding, Linear complex, complex ReLU but
# splitted for real and imag.complex LayerNorm splitted for real and img.
# In the last head (nn.Linear(d_mdl, n_vocb)), the abs of x is calcualted.
# h = x.abs()
# output = self.head(h)

class ComplexLinear(nn.Module):
    """y = x @ (W_r + i W_i)^T + (b_r + i b_i)"""
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_flag = bias

        # Real/imag parameters
        self.W_real = nn.Parameter(torch.empty(out_features, in_features))
        self.W_imag = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.b_real = nn.Parameter(torch.empty(out_features))
            self.b_imag = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("b_real", None)
            self.register_parameter("b_imag", None)

        self.reset_parameters()

    def reset_parameters(self):
        # Xavier-like scaling per real/imag parts
        bound = 1.0 / math.sqrt(self.in_features)
        nn.init.uniform_(self.W_real, -bound, bound)
        nn.init.uniform_(self.W_imag, -bound, bound)
        if self.bias_flag:
            nn.init.uniform_(self.b_real, -bound, bound)
            nn.init.uniform_(self.b_imag, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, in_features), complex dtype
        # (a+ib)(c+id) = (ac-bd)+i(ad+bc)
        real = x.real @ self.W_real.t() - x.imag @ self.W_imag.t()
        imag = x.real @ self.W_imag.t() + x.imag @ self.W_real.t()
        y = torch.complex(real, imag)
        if self.bias_flag:
            y = y + torch.complex(self.b_real, self.b_imag)
        return y


class ComplexReLUSplit(nn.Module):
    """Applies ReLU to real and imaginary parts separately."""
    def __init__(self):
        super().__init__()
        # self.relu = nn.ReLU()  # don't use inplace=True on real/imag views
        self.relu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(x):
            raise TypeError("ComplexReLU expects a complex tensor input")
        return torch.complex(self.relu(x.real), self.relu(x.imag))

class MagGELU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gelu = nn.GELU()  # submodule instance

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Apply GELU to the magnitude, preserve phase
        return self.gelu(z.abs()) * torch.exp(1j * torch.angle(z))


# class ComplexLayerNormSplit(nn.Module):
#     """
#     LayerNorm for complex tensors by splitting Re/Im and applying real LN
#     over 2d features. Last dimension only.
#     """
#     def __init__(self, d: int, eps: float = 1e-5, elementwise_affine: bool = True):
#         super().__init__()
#         self.d = d
#         self.ln = nn.LayerNorm(2 * d, eps=eps, elementwise_affine=elementwise_affine)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         if not torch.is_complex(x):
#             raise TypeError("ComplexLayerNormSplit expects a complex tensor.")

#         # x_real: (..., d, 2) with last dim [real, imag]
#         xr = torch.view_as_real(x)
#         *prefix, d_, two = xr.shape
#         assert d_ == self.d and two == 2

#         # Flatten Re/Im into feature dim
#         y = self.ln(xr.reshape(*prefix, 2 * d_))
#         y = y.reshape(*prefix, d_, 2)

#         return torch.view_as_complex(y.contiguous())

class ComplexLayerNormSplit(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
        super().__init__()
        self.ln_real = nn.LayerNorm(normalized_shape, eps, elementwise_affine)
        self.ln_imag = nn.LayerNorm(normalized_shape, eps, elementwise_affine)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.ln_real(z.real) + 1j * self.ln_imag(z.imag)

# class ComplexLayerNormSplit(nn.Module):
#     def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
#         super().__init__()
#         self.ln = nn.LayerNorm(normalized_shape, eps, elementwise_affine)

#     def forward(self, z: torch.Tensor) -> torch.Tensor:
#         mag = z.abs()
#         norm_mag = self.ln(mag)
#         return norm_mag * torch.exp(1j * torch.angle(z))

class ComplexDropout(nn.Module):
    def __init__(self, p=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p)

    def forward(self, x):
        return self.dropout(x.real) + 1j * self.dropout(x.imag)


class ComplMyEmbed(nn.Module):
    def __init__(self, n_vocb , d_mdl , n_Tok, group_token, dropout):
        super().__init__()
        self.gt = group_token
        self.embed = nn.Embedding(n_vocb, 2*(d_mdl-1)//group_token)
        self.postr = nn.Parameter(torch.randn(n_Tok, 2*(d_mdl-1)//group_token))
        # self.postr = nn.Parameter(torch.randn(n_Tok, d_mdl))
        # self.posti = nn.Parameter(torch.randn(n_Tok, d_mdl))
        self.drop = ComplexDropout(p = dropout)
    def forward(self,x):
        B, T = x.shape 
        h0 = self.embed(x) + self.postr[:T]
        B, T, D = h0.shape
        h = h0.reshape(B, T // self.gt, self.gt * D)
        h = torch.fft.rfft(h, axis = -1, norm = "ortho")
        return self.drop(h), h0
    

class ComplMyMultiHeadAttention(nn.Module):
    def __init__(self, d_mdl, n_heads, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_mdl//n_heads
        self.linK = ComplexLinear(d_mdl, d_mdl, bias= False)
        self.linQ = ComplexLinear(d_mdl, d_mdl, bias= False)
        self.linV = ComplexLinear(d_mdl, d_mdl, bias= False)
        self.linOut = ComplexLinear(d_mdl,d_mdl, bias= False)
        self.attn_drop = ComplexDropout(p = dropout)
        self.proj_drop = ComplexDropout(p = dropout)
    
    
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

        scores_complex = torch.matmul(Q, K.transpose(-2,-1).conj())
        scores = scores_complex.real
        # scores = scores_complex.abs()
        scores = scores/math.sqrt(self.d_head)

        if attn_mask is not None:
            attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            scores = scores.masked_fill(attn_mask, float('-inf'))

        weights = F.softmax(scores, dim = -1).to(torch.complex64)
        weights = self.attn_drop(weights)
        output = torch.matmul(weights, V)
        output = output.transpose(1,2).contiguous().view(B,T,C)
        output = self.linOut(output)
        return self.proj_drop(output)

        

class ComplMyTinyTrns(nn.Module):
    def __init__(self, d_mdl , n_Tok , ffn_size, n_heads, dropout):
        super().__init__()
        self.n_Tok = n_Tok
        self.lin1 = ComplexLayerNormSplit(d_mdl)
        self.attn = ComplMyMultiHeadAttention(d_mdl, n_heads, dropout)
        self.lin2 = ComplexLayerNormSplit(d_mdl)
        self.ffn = nn.Sequential(
            ComplexLinear(d_mdl,ffn_size),
            MagGELU(),
            ComplexDropout(p = dropout),
            ComplexLinear(ffn_size,d_mdl),
            ComplexDropout(p = dropout)
        )
        
        # Build once and reuse
        mask = torch.triu(torch.ones(n_Tok, n_Tok), 1).bool()
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x):
        B, T, _ = x.shape
        attn_mask = self.causal_mask[:T, :T]             # <- slice to T
        x = x + self.attn(self.lin1(x), attn_mask = attn_mask)
        x = x + self.ffn(self.lin2(x))      
        return x




class MultiTransSentenceFFT(nn.Module):
    def __init__(self, n_vocb , d_mdl , n_Tok , ffn_size, n_heads, n_layer, group_token,  dropout):
        super().__init__()
        self.n_layer = n_layer
        self.embed = ComplMyEmbed(n_vocb, d_mdl, n_Tok, group_token,  dropout)
        self.layers = nn.ModuleList(
            ComplMyTinyTrns(d_mdl , n_Tok , ffn_size, n_heads, dropout) for _ in range(n_layer)
        )
        self.ln_f = ComplexLayerNormSplit(d_mdl)
        # self.head = nn.Linear(2*(d_mdl-1)//group_token, n_vocb)
    def forward(self,x):
        B, T = x.shape
        h, h0 = self.embed(x)
        for block in self.layers:
            h = block(h)
        h = self.ln_f(h)
        h = torch.fft.irfft(h, axis = -1, norm = "ortho").real
        h = h.reshape(B,T,-1)+h0
        # output = self.head(h)
        return h


## Second part to generate words


class MyMultiHeadAttention(nn.Module):
    def __init__(self, d_mdl, n_heads, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_mdl//n_heads
        self.linK = nn.Linear(d_mdl, d_mdl, bias=False)
        self.linQ = nn.Linear(d_mdl, d_mdl, bias=False)
        self.linV = nn.Linear(d_mdl, d_mdl, bias=False)
        self.linOut = nn.Linear(d_mdl,d_mdl, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
    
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
        self.attn = MyMultiHeadAttention(d_mdl, n_heads, dropout)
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




class MultiTransWord(nn.Module):
    def __init__(self, n_vocb , d_mdl , n_Tok , ffn_size, n_heads, n_layer,group_token, dropout):
        super().__init__()
        self.n_layer = n_layer
        self.sent_trans = MultiTransSentenceFFT(n_vocb , d_mdl, n_Tok ,
                    ffn_size, n_heads, n_layer, group_token,
                    dropout)
        self.layers = nn.ModuleList(
            MyTinyTrns(2*(d_mdl-1)//group_token , n_Tok , 2*(d_mdl-1)//group_token*4, n_heads-1, dropout) for _ in range(n_layer)
        )
        # self.head = nn.Linear(d_mdl, n_vocb, bias=False)
        self.ln_f = nn.LayerNorm(2*(d_mdl-1)//group_token)
        self.head = nn.Linear(2*(d_mdl-1)//group_token, n_vocb)
    def forward(self,x):
        h = self.sent_trans(x)
        for block in self.layers:
            h = block(h)
        h = self.ln_f(h)
        output = self.head(h)
        return output