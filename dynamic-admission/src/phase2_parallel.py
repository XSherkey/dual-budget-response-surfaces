"""Parallel independent subproblem scans, with deterministic primal repair."""
import numpy as np
from numba import njit, prange
from phase2_baselines import repair, relaxed


@njit(parallel=True,cache=True)
def relaxed_parallel(options,starts,lk,lb):
    count = len(starts)-1
    choice = np.empty(count,np.int32)
    scores = np.empty(count,np.float64)
    for i in prange(count):
        best = -1.e99
        index = starts[i]
        for j in range(starts[i],starts[i+1]):
            a,c,v = options[j]
            s = v-lk*a-lb*c
            if s > best:
                best,index = s,j
        scores[i],choice[i] = best,index
    k = b = 0
    total = 0.
    for i in range(count):
        k += options[choice[i],0]
        b += options[choice[i],1]
        total += scores[i]
    return choice,k,b,total


@njit(cache=True)
def scan(options,starts,lk,lb,threads):
    if threads==1:
        return relaxed(options,starts,lk,lb)
    return relaxed_parallel(options,starts,lk,lb)


@njit(cache=True)
def multiplier_search(options,starts,K,B,lk,lb,threads):
    pk,pb = 1./max(K,1),1./max(B,1)
    upper,best = 1.e99,-1
    best_plan = np.empty(len(starts)-1,np.int32)
    best_lk,best_lb = lk,lb
    no_improve = 0
    for step in range(32):
        chosen,k,b,score = scan(options,starts,lk*pk,lb*pb,threads)
        current = score+lk*K*pk+lb*B*pb
        if current<upper:
            upper,best_lk,best_lb = current,lk,lb
            no_improve = 0
        else:
            no_improve += 1
        if step==0 or step%6==5 or step==31:
            plan,value = repair(options,starts,chosen,K,B,pk,pb,16)
            if value>best:
                best,best_plan = value,plan
        if upper-best<.999999:
            break
        dk,db = (k-K)*pk,(b-B)*pb
        norm = dk*dk+db*db
        if norm==0.:
            break
        gain = (1.25 if no_improve<8 else .5)*max(0.,current-best)/norm
        lk,lb = max(0.,lk+gain*dk),max(0.,lb+gain*db)
    return best_plan,best,upper,best_lk,best_lb,step+1


class ParallelSearch:
    def __init__(self,fronts,method,threads):
        self.options = np.asarray([p[:3] for f in fronts for p in f],np.int64)
        self.witness = [p[3] for f in fronts for p in f]
        self.starts = np.r_[0,np.cumsum(list(map(len,fronts)))].astype(np.int32)
        self.method = method
        self.threads = threads
        self.prices = (0.,0.)
        self.array_bytes = self.options.nbytes+self.starts.nbytes

    def query(self,K,B):
        info = {}
        if self.method.startswith("dual"):
            lk,lb = self.prices
            choice,best,bound,lk,lb,steps = multiplier_search(self.options,self.starts,K,B,
                                            lk*max(K,1),lb*max(B,1),self.threads)
            if self.method=="dual_warm":
                self.prices = lk/max(K,1),lb/max(B,1)
            info = dict(dual_bound=float(bound),dual_steps=int(steps))
        else:
            best = -1
            for price in (.25,1.,4.):
                pk,pb = price/max(K,1),1./max(B,1)
                plan,_,_,_ = scan(self.options,self.starts,pk,pb,self.threads)
                repaired,value = repair(self.options,self.starts,plan,K,B,pk,pb,24)
                if value>best:
                    best,choice = value,repaired
        result = {}
        for i in choice:
            result.update(self.witness[i])
        return int(best),result,info

