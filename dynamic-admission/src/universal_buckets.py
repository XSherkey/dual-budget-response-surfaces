"""Epoch-invariant integer geometric buckets for a fixed utility envelope."""
from __future__ import annotations
import numpy as np

def thresholds(upper: int, epsilon_ppm: int, height: int) -> np.ndarray:
    if upper < 0 or epsilon_ppm < 0 or height < 1:
        raise ValueError("upper/epsilon/height out of range")
    if epsilon_ppm==0:
        return np.arange(1,upper+2,dtype=np.int64)
    denominator=1_000_000*height
    edges=[1]
    while edges[-1] <= upper:
        lo=edges[-1]
        edges.append(lo+(lo*epsilon_ppm+denominator-1)//denominator)
    return np.asarray(edges,dtype=np.int64)

def lookup(edges: np.ndarray, upper: int) -> np.ndarray:
    if upper < 0 or int(edges[-1]) <= upper:
        raise ValueError("edges must include a boundary above upper")
    return np.searchsorted(edges,np.arange(upper+1,dtype=np.int64),side="right").astype(np.int32)

def slice_edges(universal: np.ndarray, upper: int) -> np.ndarray:
    if upper < 0 or int(universal[-1]) <= upper:
        raise ValueError("universal thresholds do not cover this utility")
    end=int(np.searchsorted(universal,upper,side="right"))+1
    return universal[:end]

