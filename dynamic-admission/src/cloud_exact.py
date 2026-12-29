"""Independent integer multiple-choice DP with executable backtracking."""
import numpy as np
from numba import njit, prange


@njit(cache=True,parallel=True)
def advance(prev,out,take,options,inverse):
    # One independent contiguous scan per k. Index 0 always denotes skip.
    width = out.shape[1]
    for k in prange(len(out)):
        i = min(np.int64(k),len(prev)-1)
        out[k,:] = prev[i,:]
        take[k,:] = 0
        for j in range(1,len(options)):
            a,b,v = options[j]
            if a>k:
                continue
            i = min(np.int64(k)-a,len(prev)-1)
            if inverse:
                # Minimum cost of achieving at least u utility with count <= k.
                for u in range(width):
                    z = prev[i,max(0,u-v)] + b
                    if z < out[k,u]:
                        out[k,u],take[k,u] = z,j
            else:
                for c in range(b,width):
                    z = prev[i,c-b]+v
                    if z > out[k,c]:
                        out[k,c],take[k,c] = z,j


class ExactDP:
    def __init__(self,fronts,K,B,*,inverse=None,trace=True):
        self.fronts,self.K,self.B = fronts,K,B
        upper = sum(int(max(z[2] for z in f)) for f in fronts)
        if max(upper,B,sum(int(max(z[1] for z in f)) for f in fronts)) >= 2**30:
            raise OverflowError('outside int32 exact envelope')
        self.inverse = upper < B if inverse is None else inverse
        width = 1+(upper if self.inverse else B)
        prev = np.zeros((1,width),np.int32)
        if self.inverse:
            prev[0,1:] = 2**30
        self.steps = []
        self.temp = 0
        for f in fronts:
            opts = np.array([(0,0,0)]+[z[:3] for z in f],np.int32)
            n = min(K+1,len(prev)+int(opts[:,0].max()))
            out = np.empty((n,width),np.int32)
            if len(f)>65535:
                raise OverflowError('backpointer overflow')
            take = np.empty(out.shape,np.uint8 if len(f)<256 else np.uint16)
            advance(prev,out,take,opts,self.inverse)
            if trace:
                self.steps.append(take)
            self.temp = max(self.temp,prev.nbytes+opts.nbytes+(0 if trace else take.nbytes))
            prev = out
            del take
        self.table = prev

    def value(self,k,b):
        if not (0<=k<=self.K and 0<=b<=self.B):
            raise ValueError('outside envelope')
        row = self.table[min(k,len(self.table)-1)]
        return int(np.searchsorted(row,b,side='right')-1 if self.inverse else row[b])

    def query(self,k,b):
        v = self.value(k,b)
        pos = v if self.inverse else b
        w = {}
        if not self.steps:
            raise RuntimeError('trace disabled')
        for i in range(len(self.steps)-1,-1,-1):
            take = self.steps[i]
            j = int(take[min(k,len(take)-1),pos])
            if j:
                a,c,u,plan = self.fronts[i][j-1]
                assert w.keys().isdisjoint(plan)
                w.update(plan)
                k -= a
                pos = max(0,pos-(u if self.inverse else c))
        return v,w

    def memory_breakdown(self):
        p = self.table.nbytes+sum(x.nbytes for x in self.steps)
        return dict(R=0,I_meta_v3=0,I_core=p,P=p,T=self.temp)
