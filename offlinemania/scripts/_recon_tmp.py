import os
import h5py
import numpy as np

d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Game', 'OfflineMania', 'Datasets')


def rows(f):
    with h5py.File(os.path.join(d, f), 'r') as h:
        return {h['observations'][i].tobytes(): i for i in range(h['observations'].shape[0])}


big = {}
for f in ['basic.h5', 'medium.h5', 'expert.h5', 'mixLarge_1.h5', 'mixLarge_2.h5']:
    r = rows(f)
    big[f] = r
    print(f, len(r))

for small in ['basicSmall.h5', 'mixSmall.h5']:
    r = rows(small)
    print('==', small, len(r))
    for f, rr in big.items():
        common = sum(1 for k in r if k in rr)
        print(f'   in {f}: {common}/{len(r)} ({100*common/len(r):.1f}%)')
