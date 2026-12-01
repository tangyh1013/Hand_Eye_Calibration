"""Reorder complete station observations; do not change observation contents."""
import numpy as np
from itertools import permutations


def order_plan(plan):
    result=[]
    def cost(a,b):
        d=max(abs(np.asarray(a['q_rad'])-b['q_rad']))
        return max(.3,1.875*d/.8,(5.774*d/1.6)**.5)
    stations=list(dict.fromkeys(row['board_id'] for row in plan))
    layouts={row['board_id']:row['station'] for row in plan}
    def travel(route):
        distance=0.;turn=0.
        for a,b in zip(route,route[1:]):
            a,b=layouts[a],layouts[b]
            distance+=np.hypot(a['distance_axis_m']-b['distance_axis_m'],a['lateral_m']-b['lateral_m'])
            turn+=abs((a['yaw_offset_deg']-b['yaw_offset_deg']+180)%360-180)
        return (round(float(distance),9),round(float(turn),9),tuple(route))
    # Above the exact-search bound, retain the authored station sequence.
    # A multi-heading plan groups in-place turns before moving to the next XY.
    if 0<len(stations)<=8:
        stations=list(min(([stations[0],*tail] for tail in permutations(stations[1:])),key=travel))
    for station in stations:
        remaining=[row for row in plan if row['board_id']==station]
        route=[remaining.pop(0)]
        while remaining:
            i=min(range(len(remaining)),key=lambda i:cost(route[-1],remaining[i]))
            route.append(remaining.pop(i))
        def length(r):return sum(cost(a,b) for a,b in zip(r,r[1:]))
        changed=True
        while changed:
            changed=False
            for i in range(1,len(route)-1):
                for j in range(i+1,len(route)):
                    candidate=route[:i]+route[i:j+1][::-1]+route[j+1:]
                    if length(candidate)<length(route)-1e-9:
                        route=candidate;changed=True
        result.extend(route)
    return result
