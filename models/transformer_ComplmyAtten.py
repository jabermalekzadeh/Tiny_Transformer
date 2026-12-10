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
        self.relu = nn.ReLU()  # don't use inplace=True on real/imag views

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(x):
            raise TypeError("ComplexReLU expects a complex tensor input")
        return torch.complex(self.relu(x.real), self.relu(x.imag))


class ComplexLayerNormSplit(nn.Module):
    """
    LayerNorm for complex tensors by splitting Re/Im and applying real LN
    over 2d features. Last dimension only.
    """
    def __init__(self, d: int, eps: float = 1e-5, elementwise_affine: bool = True):
        super().__init__()
        self.d = d
        self.ln = nn.LayerNorm(2 * d, eps=eps, elementwise_affine=elementwise_affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(x):
            raise TypeError("ComplexLayerNormSplit expects a complex tensor.")

        # x_real: (..., d, 2) with last dim [real, imag]
        xr = torch.view_as_real(x)
        *prefix, d_, two = xr.shape
        assert d_ == self.d and two == 2

        # Flatten Re/Im into feature dim
        y = self.ln(xr.reshape(*prefix, 2 * d_))
        y = y.reshape(*prefix, d_, 2)

        return torch.view_as_complex(y.contiguous())




class ComplMyEmbed(nn.Module):
    def __init__(self, n_vocb , d_mdl , n_Tok):
        super().__init__()
        self.embed = nn.Embedding(n_vocb, d_mdl)
        self.post = nn.Parameter(torch.randn(n_Tok, d_mdl))
    def forward(self,x):
        B, T = x.shape
        # h0 = self.embed(x) + self.post[:T]
        h = torch.complex(self.embed(x),self.post[:T])
        return h

class ComplMyMultiHeadAttention(nn.Module):
    def __init__(self, d_mdl, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_mdl//n_heads
        self.linK = ComplexLinear(d_mdl, d_mdl, bias= False)
        self.linQ = ComplexLinear(d_mdl, d_mdl, bias= False)
        self.linV = ComplexLinear(d_mdl, d_mdl, bias= False)
        self.linOut = ComplexLinear(d_mdl,d_mdl, bias= False)
    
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
        output = torch.matmul(weights, V)
        output = output.transpose(1,2).contiguous().view(B,T,C)
        output = self.linOut(output)
        return output, weights

        


class ComplMyTinyTrns(nn.Module):
    def __init__(self, d_mdl , n_Tok , ffn_size, n_heads):
        super().__init__()
        self.n_Tok = n_Tok
        self.attn = ComplMyMultiHeadAttention(d_mdl, n_heads)
        self.ffn = nn.Sequential(
            ComplexLinear(d_mdl,ffn_size),
            ComplexReLUSplit(),
            ComplexLinear(ffn_size,d_mdl)
        )
        self.lin1 = ComplexLayerNormSplit(d_mdl)
        self.lin2 = ComplexLayerNormSplit(d_mdl)
    def forward(self, x):
        attn_mask = torch.triu(torch.ones(self.n_Tok,self.n_Tok),1).bool().to(x.device)
        h0,_ = self.attn(x, attn_mask = attn_mask)
        h = self.lin1(x+h0)
        h2 = self.ffn(h)
        h = self.lin2(h2+h)       
        return h




class ComplMyMultiTrans(nn.Module):
    def __init__(self, n_vocb , d_mdl , n_Tok , ffn_size, n_heads, n_layer):
        super().__init__()
        self.n_layer = n_layer
        self.layers = nn.ModuleList(
            ComplMyTinyTrns(d_mdl , n_Tok , ffn_size, n_heads) for _ in range(n_layer)
        )
        self.head = nn.Linear(d_mdl, n_vocb)
    def forward(self,x):
        for i in range(self.n_layer):
            x = self.layers[i](x)
        h = x.abs()
        output = self.head(h)
        return output