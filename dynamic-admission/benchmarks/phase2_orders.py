from random import Random

def queries(K,B,seed):
    rng=Random(seed)
    centers=[(round(K*rng.uniform(.22,.78)),round(B*rng.uniform(.22,.78))) for _ in range(24)]
    weights=[1/(i+1)**1.25 for i in range(len(centers))]
    base=centers[0]
    return {
        "zipf":rng.choices(centers,weights,k=1024),
        "repeat":[centers[(j//8)%8] for j in range(1024)],
        "local":[(min(K,round(base[0]*rng.uniform(.9,1.1))),
                  min(B,round(base[1]*rng.uniform(.9,1.1)))) for _ in range(1024)],
        "monotone":sorted((round(K*(.1+.8*i/31)),round(B*(.1+.8*j/31)))
                          for i in range(32) for j in range(32))
    }
