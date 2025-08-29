import re

import torch
from torch import nn
from torch.nn import functional as F
from torch import optim


torch.manual_seed(1337)


with open('input.txt', 'r') as file:
    words = re.split(r'\s', re.sub(r'[^a-zA-Z0-9\s]', '', file.read().lower()))
    vocab = sorted(list(set(words)))


stoi = { word: i for i, word in enumerate(vocab) }
itos = { i: word for i, word in enumerate(vocab) }

words = torch.tensor([stoi[word] for word in words])  # 200k words


class Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(len(vocab), 100)
        self.layer2 = nn.Linear(100, len(vocab))

    def forward(self, x, target=None):
        embedding = self.embedding(x)

        if target is not None:
            loss = F.cross_entropy(self.layer2(embedding), target)
            
            return embedding, loss

        return embedding




device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

m = Model()
m.to(device)


offset = 3  # inclusive and 1= 1 word around
batch_size = 19000  # actual num of examples is batch_size * offset * 2
optimizer = optim.Adam(m.parameters(), lr=1e-1)


for i in range(10000):
    train_x = torch.randint(offset, len(words) - offset, (batch_size, 1))
    tensor_offset = torch.cat([torch.arange(offset) - offset, torch.arange(offset) + 1])
    train_y = (train_x + tensor_offset).flatten()
    train_x = train_x.flatten().repeat_interleave(offset * 2, dim=0)

    train_x = words[train_x]
    train_y = words[train_y]

    train_x = train_x.to(device)
    train_y = train_y.to(device)

    optimizer.zero_grad()
    embedding, loss = m(train_x, train_y)
    loss.backward()
    optimizer.step()

    e = m(torch.tensor([stoi['person'], stoi['man']], device=device))
    similarity1 = torch.dot(e[0], e[1]) / (torch.norm(e[0]) * torch.norm(e[1]))

    e = m(torch.tensor([stoi['car'], stoi['cat']], device=device))
    similarity2 = torch.dot(e[0], e[1]) / (torch.norm(e[0]) * torch.norm(e[1]))
    # print(f'sim: {similarity1.item(): .3f}, dif: {similarity2.item(): .3f}')

    print(loss.item())
