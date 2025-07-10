import torch
import torch.nn as nn
import random
import torch.nn.functional as F
sentences = [
    "I like apples",
    "You like bananas",
    "We like oranges",
    "They eat apples",
    "I eat bananas",
    "I play football",
    "I read book",
    "I eat cherry",
    "I speak English",
    "I drink water",
    "I drink wine",
    "I order tea"
]

vocab = sorted({w for s in sentences for w in s.split()})

stoi = {}
invi = {}
for i, w in enumerate(vocab):
    stoi.update({w:i})
    invi.update({i:w})

pairs = []
for s in sentences:
    sw = s.split()
    # print(sw)
    for i in range(1,len(sw)):
        cntx = [stoi.get(swi) for swi in sw[:i]]
        trgt = stoi.get(sw[i])
        pairs.append((cntx,trgt))

class TinyTrns(nn.Module):
    def __init__(self, n_vocb = 15, d_mdl = 16, n_Tok = 4):
        super().__init__()
        self.embed = nn.Embedding(n_vocb, d_mdl)
        self.post = nn.Parameter(torch.randn(n_Tok, d_mdl))
        self.attn = nn.MultiheadAttention(d_mdl, num_heads= 1, batch_first= True)
        self.ffn = nn.Sequential(
            nn.Linear(d_mdl,64),
            nn.ReLU(),
            nn.Linear(64,d_mdl)
        )
        self.lin1 = nn.LayerNorm(d_mdl)
        self.lin2 = nn.LayerNorm(d_mdl)
        self.head = nn.Linear(d_mdl, n_vocb)
    def forward(self, x):
        B, T = x.shape
        h = self.embed(x) + self.post[:T]
        attn_mask = torch.triu(torch.ones(T,T),1).bool().to(x.device)
        h2,_ = self.attn(h,h,h, attn_mask = attn_mask)
        h = self.lin1(h+h2)
        h2 = self.ffn(h)
        h = self.lin2(h2+h)
        output = self.head(h)
        return output
    
model = TinyTrns(len(vocab))
optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-3)
epochs = 2000
for epoch in range(epochs):
    cn, tg = random.choice(pairs)
    x = torch.tensor(cn).unsqueeze(0)
    y = torch.tensor(tg).unsqueeze(0)
    pre = model(x)[:,-1,:]
    loss = F.cross_entropy(pre, y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    if not epoch%200:
        print(f"Loss: {loss.item():0.4f}")


def predict(sent):
    print(sent)
    cn = torch.tensor([stoi.get(w) for w in sent.split()]).unsqueeze(0)
    # with torch.no_grad:
    pred = model(cn)[:,-1,:]
    _, ind = torch.max(pred, 1)
    pred_wrd = invi.get(ind.item())
    print(f" {sent} {pred_wrd}")
    return 

sent = "I eat"
predict(sent)