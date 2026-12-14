"""Fit a diagonal Gaussian mixture by EM, then generate a point cloud."""
import argparse
from pathlib import Path
import numpy as np

def make(seed=42):
    r=np.random.default_rng(seed)
    train=np.concatenate([r.normal(mu,[.55,.4],size=(120,2)) for mu in [(-2,-1),(2,1)]])
    means=np.array([[-1.,0.],[1.,0.]])
    var=np.ones((2,2))
    weights=np.full(2,.5)
    history=[]
    for i in range(31):
        delta=train[:,None,:]-means
        logp=np.log(weights)-np.log(2*np.pi)-.5*(np.log(var)+delta**2/var).sum(axis=2)
        peaks=logp.max(axis=1,keepdims=True)
        probs=np.exp(logp-peaks)
        denom=probs.sum(axis=1,keepdims=True)
        history.append(float((peaks+np.log(denom)).sum()))
        if i==30:
            break
        probs/=denom
        mass=probs.sum(axis=0)
        weights=mass/len(train)
        means=probs.T@train/mass[:,None]
        var=np.maximum(1e-5,(probs[:,:,None]*(train[:,None,:]-means)**2).sum(axis=0)/mass[:,None])
    j=r.choice(2,len(train),p=weights)
    return train,r.normal(means[j],np.sqrt(var[j])),history

def svg(path,train,generated):
    circles=[f'<circle cx="{320+65*x:.1f}" cy="{180-60*y:.1f}" r="3" fill="{color}" opacity=".55"/>'
             for rows,color in ((train,"#2563eb"),(generated,"#ea580c")) for x,y in rows]
    path.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360">'
                    '<rect width="640" height="360" fill="white"/>'+"".join(circles)+'</svg>')

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",type=Path,default=Path("mixture.svg"))
    a=p.parse_args()
    train,gen,ll=make(a.seed)
    svg(a.output,train,gen)
    print(f"Likelihood: {ll[0]:.2f} -> {ll[-1]:.2f} (blue: training; orange: generated)")
