"""Independent educational implementation: random-walk MH and parallel tempering."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def log_target(x,d=6.):
    return np.logaddexp(-.5*(x+d/2)**2,-.5*(x-d/2)**2)-np.log(2*np.sqrt(2*np.pi))

def sample(n=10000,burn=2000,scale=1.,d=6.,betas=(1.,.5,.25,.125),seed=42):
    beta=np.asarray(betas,float)
    if not 0<=burn<n or scale<=0 or d<=0 or not len(beta) or beta[0]!=1 or np.any(beta<=0) or np.any(np.diff(beta)>=0):raise ValueError('Invalid sampler settings')
    rng=np.random.default_rng(seed);x=np.full(len(beta),-d/2);lp=log_target(x,d);out=np.empty(n-burn);accepted=np.zeros(len(beta));swaps=np.zeros(max(0,len(beta)-1));attempts=np.zeros_like(swaps)
    for t in range(n):
        proposed=x+rng.normal(0,scale/np.sqrt(beta),len(beta));proposed_lp=log_target(proposed,d);accept=np.log(rng.random(len(beta)))<beta*(proposed_lp-lp)
        x[accept]=proposed[accept];lp[accept]=proposed_lp[accept];accepted+=accept
        for i in range(t%2,len(beta)-1,2):
            attempts[i]+=1
            if np.log(rng.random())<(beta[i]-beta[i+1])*(lp[i+1]-lp[i]):
                x[[i,i+1]]=x[[i+1,i]];lp[[i,i+1]]=lp[[i+1,i]];swaps[i]+=1
        if t>=burn:out[t-burn]=x[0]
    return out,{'local_acceptance':(accepted/n).tolist(),'swap_acceptance':np.divide(swaps,attempts,out=np.zeros_like(swaps),where=attempts>0).tolist(),'proposal_evaluations':int(n*len(beta))}

def summary(x):return {'mean':float(np.mean(x)),'right_mode_fraction':float(np.mean(x>0)),'sign_crossings':int(np.count_nonzero(np.diff(x>0)))}

def experiment(n=12000,burn=2000,d=8.,seed=42):
    a,da=sample(n,burn,d=d,betas=(1.,),seed=seed);b,db=sample(n,burn,d=d,seed=seed+1)
    table=pd.DataFrame([{'sampler':'RWM',**summary(a),'proposal_evaluations':da['proposal_evaluations']},{'sampler':'Parallel tempering',**summary(b),'proposal_evaluations':db['proposal_evaluations']}]).set_index('sampler')
    return a,b,table
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--iterations',type=int,default=12000);p.add_argument('--burn',type=int,default=2000);p.add_argument('--separation',type=float,default=8.);a=p.parse_args();x,y,s=experiment(a.iterations,a.burn,a.separation);out=Path('results');out.mkdir(exist_ok=True);s.to_csv(out/'diagnostics.csv');print(s)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(10,6));grid=np.linspace(-a.separation/2-4,a.separation/2+4,300)
    for i,(name,chain) in enumerate([('Random-walk MH',x),('Parallel tempering',y)]):
        ax[i,0].plot(chain,lw=.5);ax[i,0].set(title=name,ylabel='State',xlabel='Retained iteration');ax[i,1].hist(chain,bins=50,density=True,alpha=.55);ax[i,1].plot(grid,np.exp(log_target(grid,a.separation)),color='black');ax[i,1].set(xlabel='State',ylabel='Density')
    fig.tight_layout();fig.savefig(out/'chains.png',dpi=150);plt.close(fig)
