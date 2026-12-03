"""One-row accumulation as a follow-up to heap-streaming joins."""
import numpy as np
from numba import njit
from time import perf_counter

from algorithms import StreamingIndex, Node, thresholds, WORK_LIMIT, LABEL_LIMIT

ROW_LIMIT = 2_000_000


@njit(cache=True)
def offsets(table, kmax):
    positions = np.zeros(kmax+2, np.int32)
    i = 0
    for k in range(kmax+1):
        positions[k] = i
        while i<len(table) and table[i,0]==k:
            i+=1
    positions[kmax+1]=i
    return positions


@njit(cache=True)
def row_join(left, right, km, bm, edges, upper, work_limit):
    approximate = len(edges)>0
    span = len(edges) if approximate else bm+1
    left_max=left[-1,0]
    right_max=right[-1,0]
    starts_l=offsets(left,left_max)
    starts_r=offsets(right,right_max)
    # One slot per reachable cost coordinate (exact) or value bucket (approximate).
    row_cost=np.empty(span,np.int32)
    row_value=np.empty(span,np.int32)
    row_l=np.empty(span,np.int32)
    row_r=np.empty(span,np.int32)
    # Integer-cost prefix maximum across previously retained count rows.
    history=np.full(bm+2,-1,np.int32)
    positive_bucket=np.empty(upper+1 if approximate and upper<=2_000_000 else 0,np.int32)
    if len(positive_bucket):
        i=0
        for value in range(len(positive_bucket)):
            while i<len(edges) and edges[i]<=value:
                i+=1
            positive_bucket[value]=i
    labels=np.empty((1024,3),np.int32)
    back=np.empty((1024,2),np.int32)
    length=work=0
    for k in range(km+1):
        row_value.fill(-1)
        for kl in range(max(0,k-right_max),min(k,left_max)+1):
            kr=k-kl
            for il in range(starts_l[kl],starts_l[kl+1]):
                bl=left[il,1]
                vl=left[il,2]
                for ir in range(starts_r[kr],starts_r[kr+1]):
                    b=bl+right[ir,1]
                    if b>bm:
                        break
                    value=vl+right[ir,2]
                    if approximate:
                        idx=positive_bucket[value] if len(positive_bucket) else np.searchsorted(edges,value,side="right")
                        take=row_value[idx]<0 or b<row_cost[idx] or (b==row_cost[idx] and value>row_value[idx])
                    else:
                        idx=b
                        take=value>row_value[idx]
                    if take:
                        row_cost[idx]=b
                        row_value[idx]=value
                        row_l[idx],row_r[idx]=il,ir
                    work+=1
            if work>work_limit:
                return labels[:0],back[:0],work,1
        if approximate:
            present=np.flatnonzero(row_value>=0)
            # Only sort representatives for one count, no candidate product.
            keys=row_cost[present].astype(np.int64)*(upper+1)+upper-row_value[present]
            visit=present[np.argsort(keys)]
        else:
            visit=np.flatnonzero(row_value>=0)
        for idx in visit:
            b,v=row_cost[idx],row_value[idx]
            q=b+1
            top=-1
            while q:
                top=max(top,history[q])
                q-=q & -q
            if top>=v:
                continue
            if length==LABEL_LIMIT:
                return labels[:0],back[:0],work,2
            if length==len(labels):
                new_length=min(LABEL_LIMIT,2*length)
                larger=np.empty((new_length,3),np.int32)
                larger_back=np.empty((new_length,2),np.int32)
                larger[:length]=labels
                larger_back[:length]=back
                labels,back=larger,larger_back
            labels[length,0]=k
            labels[length,1]=b
            labels[length,2]=v
            back[length,0]=row_l[idx]
            back[length,1]=row_r[idx]
            length+=1
            q=b+1
            while q<len(history):
                history[q]=max(history[q],v)
                q+=q & -q
    return labels[:length].copy(),back[:length].copy(),work,0


class RowIndex(StreamingIndex):
    def join(self,left,right):
        if perf_counter()>self.deadline:
            raise TimeoutError("row build time")
        k=min(self.k,left.max_k+right.max_k)
        b=min(self.b,left.max_b+right.max_b)
        if b>=ROW_LIMIT:
            raise MemoryError("one-row cost width guard")
        upper=left.upper+right.upper
        edges=thresholds(upper,self.epsilon_ppm,self.height) if self.epsilon_ppm else np.empty(0,np.int64)
        grid,links,work,status=row_join(left.table,right.table,k,b,edges,upper,WORK_LIMIT-self.generated)
        self.generated+=work
        if status:
            raise MemoryError("row candidate work limit" if status==1 else "row output label limit")
        assert len(grid) and tuple(grid[0])==(0,0,0)
        lt=np.uint16 if len(left.table)<=65536 else np.uint32
        rt=np.uint16 if len(right.table)<=65536 else np.uint32
        node=Node(grid,(left,right),links[:,0].astype(lt),links[:,1].astype(rt),max_k=k,max_b=b,upper=upper)
        self.max_output=max(self.max_output,len(grid))
        self.nodes.append(node)
        left.table=right.table=None
        return node
