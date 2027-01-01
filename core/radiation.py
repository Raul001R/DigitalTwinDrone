import numpy as np
import matplotlib.pyplot as plt
#source strength S,background rate B,reading time t
rng = np.random.default_rng()


def expected_rate(drone_pos,source_pos,s,b,t):
    d = drone_pos - source_pos
    d = np.sqrt(np.sum(np.square(d)))
    min_d = .01
    lam = t * ((s/max(d**2,min_d)) + b)
    return lam

def detector_reading(lam):
    counts = rng.poisson(lam)
    return counts

def heatmap_check(source_pos,s,b,t):
    xs = np.linspace(0,10,num=50)
    ys = np.linspace(0,10,num=50)
    lam_grid= np.zeros((50,50))
    for idx_y, cord_y in enumerate(ys):
        for idx_x,cord_x in enumerate(xs):
            drone_pos = np.array([cord_x,cord_y,1])
            lam = expected_rate(drone_pos,source_pos,s,b,t)
            lam_grid[idx_y,idx_x] = lam
    plt.imshow(lam_grid,origin='lower',extent=[0, 10, 0, 10])
    plt.show()

if __name__ == "__main__":
    heatmap_check(np.array([5, 5, 0]),1000,1,1)