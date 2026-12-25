import numpy as np
import matplotlib.pyplot as plt
#source strength S,background rate B,reading time t
rng = np.random.default_rng()


def detector_reading(drone_pos,source_pos,s,b,t):
    d = drone_pos - source_pos
    d = np.sqrt(np.sum(np.square(d)))
    min_d = .01
    lam = t * ((s/max(d**2,min_d)) + b)
    counts = rng.poisson(lam)
    return counts