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
## With complex wieghts it is more accurate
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
    def __init__(self, n_vocb , d_mdl , n_Tok, dropout):
        super().__init__()
        # self.embedr = nn.Embedding(n_vocb, 2*d_mdl)

        self.embedr = nn.Embedding(n_vocb, d_mdl)
        self.embedi = nn.Embedding(n_vocb, d_mdl)
        # self.post = nn.Parameter(torch.randn(n_Tok, d_mdl))
        self.drop = ComplexDropout(p = dropout)
    def forward(self,x):
        B, T = x.shape
        # h0 = self.embed(x) + self.post[:T]
        # h = torch.complex(self.embedr(x),self.post[:T])
        h = torch.complex(self.embedr(x),self.embedi(x))
        # h = h + self.post
        # h = torch.polar(self.embedr(x),self.embedi(x))

        # out = self.embedr(x)
        # real, imag = out.chunk(2, dim=-1)

        # h = torch.complex(real, imag)
        return self.drop(h)
    

class ComplMyMultiHeadAttention(nn.Module):
    def __init__(self, d_mdl, n_heads, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_mdl//n_heads
        # self.linKr = nn.Parameter(torch.empty(n_Tok, d_mdl))
        self.linK = ComplexLinear(d_mdl, d_mdl, bias= False)
        self.linQ = ComplexLinear(d_mdl, d_mdl, bias= False)
        self.linV = ComplexLinear(d_mdl, d_mdl, bias= False)
        # self.linV2 = ComplexLinear(d_mdl, d_mdl, bias= False)
        # self.linOut = ComplexLinear(2*d_mdl-1,d_mdl, bias= False)
        self.linOut = ComplexLinear(d_mdl,d_mdl, bias= False)
        self.attn_drop = ComplexDropout(p = dropout)
        # self.attn_drop2 = ComplexDropout(p = dropout)
        # self.attn_drop = nn.Dropout(p = dropout)
        self.proj_drop = ComplexDropout(p = dropout)

    
    
    def forward(self,x, attn_mask = None):
        B, T, C = x.shape

        Q = self.linQ(x)
        K = self.linK(x)
        V = self.linV(x)
        # V2 = self.linV2(x)


        # Ks = K.cumsum(axis = 1)
        # Qs = Q.cumsum(axis = 1)
        # Vs = V.cumsum(axis = 1)

        # def split_heads(x):
        #     return x.view(B,T,self.n_heads,self.d_head).transpose(1,2)
        # Q = split_heads(Q)
        # K = split_heads(K)
        # V = split_heads(V)

        # scores_complex = torch.matmul(Q, K.transpose(-2,-1).conj())
        # scores = scores_complex.real
        # # scores = scores_complex.abs()
        # scores = scores/math.sqrt(self.d_head)
        # Skk = K*torch.conj(K)
        # Sqq = Q*torch.conj(Q)

        # counts = torch.arange(1, T+1, device=x.device).view(1, -1, 1)
        # CSD = Ks*torch.conj(Q)
        # CSD= CSD.cumsum(axis = 1)/counts
        
        # CSD = Ks*torch.conj(Q)/self.d_head
        # CSD = Ks*torch.conj(Qs)
        CSD = K*torch.conj(Q)
        CSD = CSD.cumsum(axis = 1)
        row_counts = torch.arange(1, T+1, device=x.device).view(1, T, 1)
        CSD = CSD/row_counts
        # Vs = Vs/row_counts

        # CSDq = Q*torch.conj(Q)
        # CSDq = CSDq.cumsum(axis = 1)
        # row_counts = torch.arange(1, T+1, device=x.device).view(1, T, 1)
        # CSDq = CSDq/row_counts
        
        # reg = 1e-6
        # eps = reg * CSDq.real.amax(dim=-1, keepdim=True) 

        # H = CSD/(CSDq+eps)


        
        # CSD = Ks*torch.conj(Qs).abs() # it doesn't change the results
        # CSD = CSD.abs()
        # l1_norms = CSD.sum(dim=-1, keepdim=True) + 1e-8  # avoid div by zero
        # CSD = CSD / l1_norms
    
 
        # CSD = K*torch.conj(Q)/torch.sqrt(Skk*Sqq)

        # CSD = CSD/torch.sqrt(CSD*torch.conj(CSD))
        
        # CSD = F.softmax(CSD.abs()/math.sqrt(self.d_head), dim = -1)
        # H = self.attn_drop(H)
        CSD = self.attn_drop(CSD)
        # full  = CSD * V

        # CSD2 = V*torch.conj(V2)
        # CSD2 = CSD2.cumsum(axis = 1)
        # row_counts = torch.arange(1, T+1, device=x.device).view(1, T, 1)
        # CSD2 = CSD2/row_counts
        # CSD2 = self.attn_drop2(CSD2)


        # _,   _, L = CSD.shape
        # n = 2*L-1
        # CSDf = torch.fft.fft(CSD, n=n, dim=-1)
        # Vf = torch.fft.fft(Vs, n=n, dim=-1)
        # full = torch.fft.ifft(CSDf * torch.conj(Vf), n=n, dim=-1)  # (B, M, n), complex
        
        full  = CSD * torch.conj(V)
        # full  = CSD * V
        # full  = CSD * CSD2

        ## Here we can enavle Same instead ComplexLinear(2*d_mdl-1,d_mdl, bias= False)
        # start = (L - 1) // 2
        # output = full[..., start:start + L]
        output = full
        # output = CSD

        # weights = F.softmax(scores, dim = -1).to(torch.complex64)
        
        # output = output.transpose(1,2).contiguous().view(B,T,C)

        ### Result of SAME and linOut(2*d_mdl-1) are same.
        output = self.linOut(output)

        return self.proj_drop(output)

        

class ComplMyTinyTrns(nn.Module):
    def __init__(self, d_mdl , n_Tok , ffn_size, n_heads, dropout):
        super().__init__()
        self.n_Tok = n_Tok
        # self.lin1 = ComplexLayerNormSplit(d_mdl)
        # self.attn = ComplMyMultiHeadAttention(d_mdl, n_heads, dropout)
        # self.lin2 = ComplexLayerNormSplit(d_mdl)
        # self.ffn = nn.Sequential(
        #     ComplexLinear(d_mdl,ffn_size),
        #     MagGELU(),
        #     ComplexDropout(p = dropout),
        #     ComplexLinear(ffn_size,d_mdl),
        #     ComplexDropout(p = dropout)
        # )

        # self.lin1 = ComplexLayerNormSplit(d_mdl)
        self.lin1 = nn.LayerNorm(d_mdl)
        self.attn = ComplMyMultiHeadAttention(d_mdl, n_heads, dropout)
        self.lin2 = nn.LayerNorm(d_mdl)
        self.ffn = nn.Sequential(
            nn.Linear(d_mdl,ffn_size),
            nn.GELU(),
            nn.Dropout(p = dropout),
            nn.Linear(ffn_size,d_mdl),
            nn.Dropout(p = dropout)
        )
        
        # Build once and reuse
        # mask = torch.triu(torch.ones(n_Tok, n_Tok), 1).bool()
        # self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x):
        # B, T, _ = x.shape
        # attn_mask = self.causal_mask[:T, :T]             # <- slice to T
        # x = x + self.attn(self.lin1(x), attn_mask = None)
        # x = torch.fft.ifft(x, axis = -1).real
        # x = x + self.ffn(self.lin2(x)) 


        x = x + self.attn(x, attn_mask = None)
        # x = self.attn(x, attn_mask = None)-x
        x = torch.fft.ifft(x, axis = -1).real
        # x = torch.fft.irfft(x, axis = -1, norm = "ortho").real
        x = self.lin1(x)
        x = x + self.ffn(x)
        # x = self.ffn(x)-x
        x = self.lin2(x) 
        x = torch.fft.fft(x, axis = -1)      
        return x




class ComplMyMultiTransNew(nn.Module):
    def __init__(self, n_vocb , d_mdl , n_Tok , ffn_size, n_heads, n_layer, dropout):
        super().__init__()
        self.n_layer = n_layer
        self.embed = ComplMyEmbed(n_vocb, d_mdl, n_Tok, dropout)
        self.layers = nn.ModuleList(
            ComplMyTinyTrns(d_mdl , n_Tok , ffn_size, n_heads, dropout) for _ in range(n_layer)
        )
        # self.ln_f = ComplexLayerNormSplit(d_mdl)
        self.ln_f = nn.LayerNorm(d_mdl)
        self.head = nn.Linear(d_mdl, n_vocb)
        # self.head = ComplexLinear(d_mdl, n_vocb)
    def forward(self,x):
        h = self.embed(x)
        for block in self.layers:
            h = block(h)
        h = torch.fft.ifft(h, axis = -1).real
        h = self.ln_f(h)
        # h = torch.fft.fft(h, axis = -1)
        # h = h.abs()

        # hr = h.real
        # hi = h.imag
        # h = torch.cat([hr, hi], dim = -1)

        output = self.head(h)
        return output

