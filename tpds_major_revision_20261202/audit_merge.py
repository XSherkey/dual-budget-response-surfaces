"""Independent brute pairs, dominance, and complete witness checks."""
from bootstrap import OUT
import json
import unittest
import numpy as np
from itertools import product
from random import Random
from algorithms import thresholds
from parallel_index import row, phase_b, lookup, offsets, run_end, ParallelIndex


def oracle(left,right,edges,K,B):
    reps={}
    for i,a in enumerate(left):
        for j,b in enumerate(right):
            k,c,v=map(int,a+b)
            if k>K or c>B:
                continue
            s=sum(edge<=v for edge in edges)
            key=k,s
            item=c,-v,i,j
            if key not in reps or item<reps[key]:
                reps[key]=item
    kept=[]
    for (k,_),(c,n,i,j) in sorted(reps.items(),key=lambda it:(it[0][0],*it[1])):
        if not any(x<=k and y<=c and z>=-n for x,y,z,_,_ in kept):
            kept.append((k,c,-n,i,j))
    return kept


class MergeAudit(unittest.TestCase):
    def test_full_frontiers(self):
        states=budgets=0
        for seed in (3,9,15,102,321,506):
            rng=Random(seed)
            fs=[]
            for group in range(2):
                front=[(0,0,0)]
                for k in (1,2,3):
                    cost=3*k+rng.randint(0,2)
                    val=75*k+rng.randint(0,8)
                    front.extend((k,cost+t,val+t) for t in range(rng.randrange(1,15)))
                fs.append(np.array(front,np.int32))
            left,right=fs
            for ppm,K,B in product((0,10000,50000,250000),(4,6),(8,19,45)):
                upper=int(left[:,2].max()+right[:,2].max())
                edges=thresholds(upper,ppm,1) if ppm else np.arange(1,upper+2,dtype=np.int64)
                values=lookup(edges,upper)
                reps=np.full((K+1,len(edges),4),2147483647,np.int32)
                for k in range(K+1):
                    row(k,left,right,offsets(left,3),offsets(right,3),run_end(left),run_end(right),
                        B,values,edges,reps[k],True)
                t,links=phase_b(reps,B)
                got=[tuple(x)+tuple(y) for x,y in zip(t.tolist(),links.tolist())]
                expected=oracle(left,right,edges,K,B)
                self.assertEqual(got,expected)
                states+=len(got)
                for k,b in product(range(K+1),range(B+1)):
                    ix=lambda xs:max((x for x in xs if x[0]<=k and x[1]<=b),key=lambda x:x[2])
                    result=ix(got)
                    self.assertEqual(result,ix(expected))
                    _,_,_,l,r=result
                    self.assertEqual(tuple(left[l]+right[r]),result[:3])
                    budgets+=1
        f=[[(0,0,0,{}),(1,2,100,{"a":("r",)}),(1,3,101,{"a":("s",)})]]
        m=ParallelIndex(f,1,3,50000,4,1,period=2)
        self.assertEqual(m.trim_count,0)
        self.assertEqual(m.query(1,3),(101,{"a":("s",)}))
        (OUT/"merge_audit.json").write_text(json.dumps(dict(states=states,budgets=budgets,violations=0)),encoding="utf8")


if __name__=="__main__":
    unittest.main()

