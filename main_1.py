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


class TinyGptNew(nn.Module):
    def __init__(self, n_vocab = len(vocab), d_model = 16, n_Tock = 2):
        super().__init__()
        self.d_model = d_model
        self.embd = nn.Embedding(n_vocab, d_model)
        self.embd_pos = nn.Parameter(torch.randn(n_Tock, d_model))
        self.lin1 = nn.Linear(d_model, d_model)
        self.relu = nn.Softplus()
        self.lin2 = nn.Linear(n_Tock*d_model,n_Tock*d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 86),
            nn.ReLU(),
            nn.Linear(86, d_model)
        )
        self.linNor1 = nn.LayerNorm(d_model)
        self.linNor2 = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_vocab)


    
    def forward(self, x):
        B, T = x.shape
        Tmax = 2
        

        h_emb = self.embd(x)
        h_pos = self.embd_pos[:T]
        h = h_emb + h_pos

        h2 = self.lin1(h)
        hp1 = self.relu(h2)
        if T < Tmax:
            pad_len = Tmax-T
            hp1 = F.pad(hp1, (0,0,0,pad_len),value=0.001)
        # hpl = hp
        hp = hp1.view(B,Tmax * self.d_model)
        hpl = torch.log(hp)
        hpl1 = self.lin2(hpl)
        # hpe = hpl
        hpl = hpl1[:, :T * self.d_model].view(B,T,self.d_model)
        hpe = torch.exp(hpl)
        h = self.linNor1(hpe+h)

        h3 = self.ffn(h)
        h = self.linNor2(h+h3)
        output = self.head(h)
        return output

model = TinyGptNew()
optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-3)

epochs = 2000
for epoch in range(epochs):
    xt, yt = random.choice(pairs)
    xt = torch.tensor(xt).unsqueeze(0)
    yt = torch.tensor(yt).unsqueeze(0)
    y_pred = model(xt)[:,-1,:]
    # print(yt)
    # print(y_pred)
    loss = F.cross_entropy(y_pred, yt)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    if not epoch%200:
        print(f"Loss: {loss:.4f}")


def predict(sent):
    word = torch.tensor([stoi.get(w) for w in sent.split()]).unsqueeze(0)
    print(word)
    y_p = model(word)[:,-1,:]
    _, indx_pred = torch.max(y_p, 1)
    next_word = invi.get(indx_pred.item())
    full_sent = f"{sent} {next_word}"

    return full_sent

print(predict("I eat"))
