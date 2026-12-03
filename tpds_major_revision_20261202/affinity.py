import ctypes as c
import os
import subprocess
from collections import defaultdict
import psutil


def core_groups():
    if hasattr(os, "sched_getaffinity"):
        allowed = os.sched_getaffinity(0)
        groups = defaultdict(list)
        topology = subprocess.check_output(["lscpu", "-p=CPU,CORE,SOCKET,NODE"], text=True)
        for line in topology.splitlines():
            if line.startswith("#"):
                continue
            cpu, core, socket, node = (int(x or "-1") for x in line.split(","))
            if cpu in allowed:
                groups[node, socket, core].append(cpu)
        if not groups:
            raise RuntimeError("No allowed CPUs in lscpu topology")
        return [sorted(groups[key]) for key in sorted(groups)]
    api=c.windll.kernel32.GetLogicalProcessorInformationEx
    n=c.c_ulong()
    api(0,None,c.byref(n))
    data=c.create_string_buffer(n.value)
    if not api(0,data,c.byref(n)):
        raise OSError("Cannot obtain physical-core topology")
    result=[]
    i=0
    while i<n.value:
        size=int.from_bytes(data[i+4:i+8],"little")
        mask=int.from_bytes(data[i+32:i+40],"little")
        result.append([x for x in range(64) if mask>>x&1])
        i+=size
    return result


def bind(p):
    groups=core_groups()
    cpus=[g[0] for g in groups]+[x for g in groups for x in g[1:]]
    allowed=psutil.Process().cpu_affinity()
    cpus=[x for x in cpus if x in allowed][:p]
    assert len(cpus)==p
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cpus)
        assert os.sched_getaffinity(0) == set(cpus)
    else:
        psutil.Process().cpu_affinity(cpus)
    return sorted(cpus)

