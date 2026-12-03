from time import perf_counter
from collections import Counter
import numpy as np
from bootstrap import core
from workloads import ColumnModel


class TimedSolver:
    def __init__(self,inst,fs,p,method):
        self.path=method.startswith("path")
        self.integer=not method.startswith("lp")
        self.inst=inst
        self.previous=[]
        self.limit=(int(method.removeprefix("path").removeprefix("col"))/1000
                    if method[:4]=="path" or method[:3]=="col" else 10)
        if self.path:
            obj=core.ReusableMILP(inst)
            self.h=obj.h
            self.rows=np.array([obj.krow,obj.brow],np.int32)
            self.options=[(1,inst.cost(i,r),inst.weights[i],{i:r}) for i,r in obj.vars]
            self.index=np.arange(len(self.options),dtype=np.int32)
        else:
            obj=ColumnModel(fs,p,self.limit,integer=self.integer)
            self.h,self.rows,self.options,self.index=obj.h,obj.rows,obj.options,obj.index
            self.array_bytes=obj.array_bytes
        assert self.h.setOptionValue("threads",p)==core.highspy.HighsStatus.kOk
        assert self.h.setOptionValue("time_limit",self.limit)==core.highspy.HighsStatus.kOk

    def query(self,k,b):
        t=perf_counter()
        self.h.changeRowsBounds(2,self.rows,np.full(2,-np.inf),np.asarray([k,b],float))
        update=perf_counter()
        if self.previous:
            a,c=k,b
            vec=np.zeros(len(self.options))
            for i in self.previous:
                ki,bi,_,_=self.options[i]
                if ki<=a and bi<=c:
                    vec[i]=1
                    a-=ki
                    c-=bi
            self.h.setSolution(len(vec),self.index,vec)
        started=perf_counter()
        before=self.h.getRunTime()
        self.h.run()
        ended=perf_counter()
        elapsed=max(0.,self.h.getRunTime()-before)
        status=self.h.getModelStatus()
        info=self.h.getInfo()
        optimal=status==core.highspy.HighsModelStatus.kOptimal
        out=dict(status=str(status),optimal=optimal)
        if self.integer:
            solution=self.h.getSolution()
            self.previous=[i for i,x in enumerate(solution.col_value) if x>.5] if solution.value_valid else []
            assignment={}
            value=0
            for i in self.previous:
                _,_,v,plan=self.options[i]
                assert not (plan.keys()&assignment.keys())
                assignment.update(plan)
                value+=v
            bound=-float(info.mip_dual_bound)
            out.update(value=value,assignment=assignment,dual_bound=bound if np.isfinite(bound) else None,
                       valid_incumbent=bool(solution.value_valid))
        else:
            out=dict(lp_bound=-float(info.objective_function_value) if optimal else None,status=str(status))
        out["timing_ms"]={"rhs":1000*(update-t),"start":1000*(started-update),
                          "call":1000*(ended-started),"solver_clock":1000*elapsed,
                          "over_clock":1000*max(0.,elapsed-self.limit),
                          "decode":1000*(perf_counter()-ended)}
        return out

