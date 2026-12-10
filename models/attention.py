import torch
import torch.nn as nn


class MultiHeadLinear(nn.Module):
    def __init__(self, d_mdl, n_Tok, num_heads):
        super().__init__()
        self.d_mdl = d_mdl
        self.num_heads = num_heads
        self.d_head = d_mdl//num_heads
        self.d_lin = n_Tok*self.d_head
        self.multihead_lin = nn.ModuleList(
            [nn.Linear(self.d_mdl, self.d_head) for _ in range(num_heads)]
        )
        self.soft = nn.Softplus()
        self.multihead = nn.ModuleList(
            [nn.Linear(self.d_lin, self.d_lin) for _ in range(num_heads)]
        )
        # self.lin1 = nn.LayerNorm(self.d_head)


    def forward(self, x):
        B, T, V = x.shape
        h = x.view(B, T, self.num_heads, self.d_head)
        h = h.permute(2,0,1,3)
        h1 = torch.zeros_like(h)
        # h1 = torch.zeros(self.num_heads, B, self.d_lin)
        for i in range(self.num_heads):
            # hi = h[i]
            h0i = self.multihead_lin[i](x)
            h0i = self.soft(h0i)
            h0i = torch.log(h0i)
            h1i = h0i.reshape(B, self.d_lin)
            h1i = self.multihead[i](h1i)         
            h1i = h1i.reshape(B, T, self.d_head)
            h1i = torch.exp(h1i)
            h1[i] = h1i
            # h1[i] = self.lin1(h0i+h1i)
        
        

        h1 = h1.permute(1,2,0,3)
        h1 = h1.reshape(B, T, self.d_mdl)
        return h1

# class MultiHeadLinear(nn.Module):
#     def __init__(self, d_mdl, n_Tok, num_heads):
#         super().__init__()
#         self.d_mdl = d_mdl
#         self.num_heads = num_heads
#         self.d_head = d_mdl//num_heads
#         self.d_lin = n_Tok*self.d_head
#         self.multihead_lin = nn.ModuleList(
#             [nn.Linear(self.d_head, self.d_head) for _ in range(num_heads)]
#         )
#         self.soft = nn.Softplus()
#         self.multihead = nn.ModuleList(
#             [nn.Linear(self.d_lin, self.d_lin) for _ in range(num_heads)]
#         )
#         self.lin1 = nn.LayerNorm(self.d_head)


#     def forward(self, x):
#         B, T, V = x.shape
#         h = x.view(B, T, self.num_heads, self.d_head)
#         h = h.permute(2,0,1,3)
#         h1 = torch.zeros_like(h)
#         # h1 = torch.zeros(self.num_heads, B, self.d_lin)
#         for i in range(self.num_heads):
#             hi = h[i]
#             h0i = self.multihead_lin[i](hi)
#             h0i = self.soft(h0i)
#             h0i = torch.log(h0i)
            
#             h1i = h0i.reshape(B, self.d_lin)
#             h1i = self.multihead[i](h1i)
            
#             h1i = h1i.reshape(B, T, self.d_head)
            
#             h1[i] = self.lin1(h0i+h1i)
        
        

#         h1 = h1.permute(1,2,0,3)
#         h1 = h1.reshape(B, T, self.d_mdl)
#         return h1
    






# class MultiHeadLinear(nn.Module):
#     def __init__(self, d_mdl, n_Tok, num_heads):
#         super().__init__()
#         self.d_mdl = d_mdl
#         self.num_heads = num_heads
#         self.d_head = d_mdl//num_heads
#         self.d_lin = n_Tok*self.d_head
#         self.multihead_lin = nn.ModuleList(
#             [nn.Linear(self.d_head, self.d_head) for _ in range(num_heads)]
#         )
#         self.soft = nn.Softplus()
#         self.multihead = nn.ModuleList(
#             [nn.Linear(self.d_lin, self.d_lin) for _ in range(num_heads)]
#         )
#         self.lin1 = nn.LayerNorm(d_mdl)


#     def forward(self, x):
#         B, T, V = x.shape
#         h = x.view(B, T, self.num_heads, self.d_head)
#         h = h.permute(2,0,1,3)
#         h0 = torch.zeros_like(h)
        
#         for i in range(self.num_heads):
#             h0[i] = self.multihead_lin[i](h[i])
#             h0[i] = self.soft(h0[i])
#             h0[i] = torch.log(h0[i])
            

#         h = h0.reshape(self.num_heads, B, self.d_lin)
#         h1 = torch.zeros_like(h)
#         for i in range(self.num_heads):
#             h1[i] = self.multihead[i](h[i])
#         h1 = h1.reshape(self.num_heads, B, T, self.d_head)

#         h1 = self.lin1(h0+h1)
#         print(h1.shape)

#         h1 = h1.permute(1,2,0,3)
#         h1 = h1.reshape(B, T, self.d_mdl)
#         h1 = self.lin1(h+h1)
#         return h1