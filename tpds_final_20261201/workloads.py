"""Fixed gang-activation workload and persistent route/column comparisons."""
import numpy as np
from scipy.sparse import csr_matrix
from random import Random
from bootstrap import core,prior


def gangs(m):
    rng = Random(74193+m)
    groups = []
    for i in range(m):
        units = (14,11,9,7)[i] if i<4 else rng.randint(1,3)
        priority = rng.randint(2,5)
        modes = []
        for j,(k,b,v) in enumerate(((1,3,2),(3,11,13),(7,26,54))):
            slots = k*units
            cost = b*units+rng.randint(0,units)
            utility = v*units*priority
            members = [f"cluster{i:03d}/mode{j}/worker{r:03d}" for r in range(slots)]
            modes.append(dict(slots=slots,cost=cost,utility=utility,members=members))
        groups.append(dict(id=f"c{i:03d}",capacity=7*units,modes=modes))
    return dict(kind="gang",groups=groups)


def front_gang(data):
    return [[(0,0,0,{})]+[(x["slots"],x["cost"],x["utility"],{group["id"]:x["members"]})
                            for x in group["modes"]] for group in data["groups"]]


def check_gang(data,assignment,k,b):
    uses = cost = utility = 0
    groups = {g["id"]:g for g in data["groups"]}
    for name, members in assignment.items():
        group = groups[name]
        mode = next((x for x in group["modes"] if x["members"]==list(members)),None)
        assert mode is not None and len(members)==len(set(members))==mode["slots"]<=group["capacity"]
        uses += len(members)
        cost += mode["cost"]
        utility += mode["utility"]
    assert uses<=k and cost<=b
    return dict(K=uses,B=cost,value=utility,assignment=assignment)


def greedy_gang(fronts,k,b):
    options = sorted(((k_i,b_i,v,group,plan) for group,f in enumerate(fronts) for k_i,b_i,v,plan in f if k_i),
                     key=lambda x:(-(x[2]/x[1]),-x[2],x[1],x[3]))
    assignment = {}
    chosen = set()
    value = 0
    for k_i,b_i,v,group,plan in options:
        if group not in chosen and k_i<=k and b_i<=b:
            chosen.add(group)
            k -= k_i
            b -= b_i
            value += v
            assignment.update(plan)
    return value,assignment,{}


class ColumnModel:
    def __init__(self,fronts,threads,limit,integer=True):
        self.options = [x for f in fronts for x in f if x[3]]
        groups = [i for i,f in enumerate(fronts) for x in f if x[3]]
        self.n = n = len(groups)
        m = len(fronts)
        self.integer = integer
        self.previous = []
        k,b,v,_ = zip(*self.options)
        cols = list(range(n))
        matrix = csr_matrix(([1.]*n+list(k)+list(b),(groups+[m]*n+[m+1]*n,cols*3)),shape=(m+2,n))
        self.index = np.arange(n,dtype=np.int32)
        self.rows = np.arange(m,m+2,dtype=np.int32)
        h = core.highspy.Highs()
        for name,val in (("threads",threads),("time_limit",limit),("random_seed",0),
                         ("output_flag",False),("mip_rel_gap",0.),("mip_abs_gap",0.)):
            assert h.setOptionValue(name,val)==core.highspy.HighsStatus.kOk
        if not integer:
            h.setOptionValue("solver","simplex")
        h.addVars(n,np.zeros(n),np.ones(n))
        if integer:
            h.changeColsIntegrality(n,self.index,np.ones(n,dtype=np.uint8))
        h.changeColsCost(n,self.index,-np.asarray(v,dtype=float))
        h.addRows(m+2,np.full(m+2,-np.inf),np.asarray([1.]*m+[0.,0.],dtype=float),
                  matrix.nnz,matrix.indptr,matrix.indices,matrix.data)
        self.h = h
        self.array_bytes = 8*(3*n+2*(m+2)+matrix.nnz)+4*(len(matrix.indices)+len(matrix.indptr))

    def query(self,k,b):
        self.h.changeRowsBounds(2,self.rows,np.full(2,-np.inf),np.asarray([k,b],dtype=float))
        if self.previous:
            start = np.zeros(self.n)
            a,c = k,b
            for j in self.previous:
                ki,bi,_,_ = self.options[j]
                if ki<=a and bi<=c:
                    start[j]=1
                    a,c=a-ki,c-bi
            self.h.setSolution(self.n,self.index,start)
        self.h.run()
        status = self.h.getModelStatus()
        info = self.h.getInfo()
        optimal = status==core.highspy.HighsModelStatus.kOptimal
        if not self.integer:
            return float(-info.objective_function_value) if optimal else None,{},dict(status=str(status))
        solution = self.h.getSolution()
        self.previous = [j for j,val in enumerate(solution.col_value) if val>.5] if solution.value_valid else []
        assignment = {}
        value = 0
        for j in self.previous:
            _,_,v,plan = self.options[j]
            assert not (set(plan)&assignment.keys())
            assignment.update(plan)
            value += v
        bound = -float(info.mip_dual_bound)
        return value,assignment,dict(status=str(status),optimal=optimal,
                                     dual_bound=bound if np.isfinite(bound) else None)

