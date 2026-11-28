import numpy as np
import torch
import torch.nn.functional as F


def step(net,optim,views):
    images,heats,coords=zip(*views)
    x=(255-torch.from_numpy(np.stack(images))).float()[:,None]/255
    truth=torch.from_numpy(np.stack(heats))
    logits,geo=net(x)
    pr=logits.sigmoid().clamp(.00001,.99999)
    positive=truth==1
    coords=[(i,*c) for i,items in enumerate(coords) for c in items]
    loss=-(positive*(1-pr).square()*pr.log()+(~positive)*(1-truth).pow(4)*pr.square()*(1-pr).log()).sum()/max(1,len(coords))
    if coords:
        t=np.asarray(coords)
        actual=geo[t[:,0].astype(int),:,t[:,2].astype(int),t[:,1].astype(int)]
        reg=F.smooth_l1_loss(actual,torch.tensor(t[:,3:],dtype=torch.float32),reduction='none')
        loss=loss+2*reg[:,:2].mean()+reg[:,2:].mean()
    optim.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),6)
    optim.step()
    return float(loss.detach())
