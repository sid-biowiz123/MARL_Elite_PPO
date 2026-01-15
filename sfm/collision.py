import numpy as np

def resolve_collisions(pos, R):
    """
    Hard-disc collision resolution to prevent overlap.
    """
    N = len(pos)
    for i in range(N):
        for j in range(i + 1, N):
            d = pos[j] - pos[i]
            dist = np.linalg.norm(d)
            if dist < 2 * R and dist > 1e-6:
                overlap = 2 * R - dist
                n = d / dist
                pos[i] -= 0.5 * overlap * n
                pos[j] += 0.5 * overlap * n
    return pos
