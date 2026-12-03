"""MMKP penalty search and Lagrangian prices with feasible primal repair."""
import numpy as np
from numba import njit


@njit(cache=True)
def relaxed(options, starts, lk, lb):
    choice = np.empty(len(starts)-1, np.int32)
    k = b = 0
    score = 0.
    for i in range(len(choice)):
        peak = -1.e99
        for j in range(starts[i], starts[i+1]):
            a,c,v = options[j]
            reduced = v-lk*a-lb*c
            if reduced > peak:
                peak, choice[i] = reduced,j
        j = choice[i]
        k += options[j,0]
        b += options[j,1]
        score += peak
    return choice,k,b,score


@njit(cache=True)
def repair(options, starts, choice, kmax, bmax, pk, pb, swaps):
    count = len(choice)
    choice = choice.copy()
    k = b = value = 0
    for j in choice:
        k += options[j,0]
        b += options[j,1]
        value += options[j,2]
    while k>kmax or b>bmax:
        best = 1.e99
        gi, gj = -1, -1
        for i in range(count):
            old = choice[i]
            ko,bo,vo = options[old]
            for j in range(starts[i], starts[i+1]):
                kn,bn,vn = options[j]
                # Monotone downgrade. Every group has an all-drop option.
                if kn>ko or bn>bo or (kn==ko and bn==bo):
                    continue
                progress = min(max(k-kmax,0),ko-kn)*pk+min(max(b-bmax,0),bo-bn)*pb
                if progress<=0:
                    continue
                priority=(vo-vn)/progress
                if priority<best:
                    best,gi,gj=priority,i,j
        if gi<0:
            raise ValueError("repair has no feasible downgrade")
        old=choice[gi]
        k+=options[gj,0]-options[old,0]
        b+=options[gj,1]-options[old,1]
        value+=options[gj,2]-options[old,2]
        choice[gi]=gj
    for _ in range(swaps):
        best = 0.
        gi, gj = -1, -1
        for i in range(count):
            old=choice[i]
            for j in range(starts[i], starts[i+1]):
                dk=options[j,0]-options[old,0]
                db=options[j,1]-options[old,1]
                dv=options[j,2]-options[old,2]
                if dv<=0 or k+dk>kmax or b+db>bmax:
                    continue
                score=dv/(1+max(0,dk)*pk+max(0,db)*pb)
                if score>best:
                    best,gi,gj=score,i,j
        if gi<0:
            break
        old=choice[gi]
        dk,db,dv=options[gj]-options[old]
        k+=dk
        b+=db
        value+=dv
        choice[gi]=gj
    return choice,value


@njit(cache=True)
def dual(options, starts, K, B, lk, lb, iterations):
    pk = 1./max(K,1)
    pb = 1./max(B,1)
    upper = 1.e99
    best = -1
    best_plan = np.empty(len(starts)-1,np.int32)
    best_lk,best_lb = lk,lb
    no_improve = 0
    for step in range(iterations):
        chosen,k,b,score=relaxed(options,starts,lk*pk,lb*pb)
        upper_now=score+lk*K*pk+lb*B*pb
        if upper_now<upper:
            upper,best_lk,best_lb=upper_now,lk,lb
            no_improve=0
        else:
            no_improve+=1
        if step==0 or step%6==5 or step+1==iterations:
            candidate,value=repair(options,starts,chosen,K,B,pk,pb,16)
            if value>best:
                best,best_plan=value,candidate
        if upper-best < .999999:
            break
        dk,db=(k-K)*pk,(b-B)*pb
        squared=dk*dk+db*db
        if squared==0.:
            break
        gain=(1.25 if no_improve<8 else .5)*max(0,upper_now-best)/squared
        lk,lb=max(0.,lk+gain*dk),max(0.,lb+gain*db)
    return best_plan, best, upper, best_lk,best_lb,step+1


class ColumnSearch:
    def __init__(self, fronts, method):
        self.options=np.array([item[:3] for front in fronts for item in front], np.int64)
        self.plans=[item[3] for front in fronts for item in front]
        self.starts=np.r_[0,np.cumsum([len(f) for f in fronts])].astype(np.int32)
        self.method=method
        self.prices=(0.,0.)
        self.array_bytes=self.options.nbytes+self.starts.nbytes

    def solve(self,K,B):
        if self.method.startswith("dual"):
            prices=(self.prices[0]*max(K,1),self.prices[1]*max(B,1)) if self.method=="dual_warm" else (0.,0.)
            choice,value,bound,lk,lb,steps=dual(self.options,self.starts,K,B,*prices,32)
            # Internal prices are scaled by the current budget. Store raw
            # multipliers to carry economically comparable prices across queries.
            self.prices=(lk/max(K,1),lb/max(B,1))
            details=dict(dual_bound=float(bound), dual_steps=int(steps))
        else:
            # Moser-style penalty construction and Khan-style feasible
            # one-group exchanges, reimplemented for these two budgets.
            best=-1
            for ratio in (.25,1.,4.):
                chosen,_,_,_=relaxed(self.options,self.starts,ratio/max(K,1),1./max(B,1))
                candidate, val=repair(self.options,self.starts,chosen,K,B,ratio/max(K,1),1./max(B,1),24)
                if val>best:
                    best,choice=val,candidate
            value=best
            details={}
        assignment={}
        for j in choice:
            assignment.update(self.plans[j])
        return int(value),assignment,details
