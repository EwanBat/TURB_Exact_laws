from typing import List
from numba import njit, prange, get_num_threads, set_num_threads
import numpy as np
import scipy.fft as sfft

class AbstractTerm:
    def __init__(self):
        pass

    def calc(self, *args, **kwargs) -> (float or List[float]):
        raise NotImplementedError("You have to reimplement this method")
    
    def calc_fourier(self, *args, **kwargs) -> (float or List[float]):
        raise NotImplementedError("You have to reimplement this method")

    def variables(self) -> List[str]:
        raise NotImplementedError("You have to reimplement this method")

    def calc_incr_traj(self, *args, **kwargs) -> (float or List[float]):
        raise NotImplementedError("You have to reimplement this method")
    
    def calc_filter(self, *args, **kwargs) -> (float or List[float]):
        raise NotImplementedError("You have to reimplement this method")

def load():
    return AbstractTerm()


@njit(parallel=True)
def calc_source_with_numba(funct, dx, dy, dz, Nx, Ny, Nz, *quantities):
    acc = 0.0

    for i in prange(Nx):
        for j in prange(Ny):
            for k in range(Nz):
                ip = i + dx - Nx * (i + dx >= Nx)
                jp = j + dy - Ny * (j + dy >= Ny)
                kp = k + dz - Nz * (k + dz >= Nz)
                acc += funct(i, j, k, ip, jp, kp, *quantities)

    return acc / (Nx * Ny * Nz)


@njit(parallel=True)
def calc_flux_with_numba(funct, dx, dy, dz, Nx, Ny, Nz, *quantities):
    acc_x = 0.0
    acc_y = 0.0
    acc_z = 0.0

    for i in prange(Nx):
        for j in prange(Ny):
            for k in range(Nz):
                ip = i + dx - Nx * (i + dx >= Nx)
                jp = j + dy - Ny * (j + dy >= Ny)
                kp = k + dz - Nz * (k + dz >= Nz)
                x, y, z = funct(i, j, k, ip, jp, kp, *quantities)
                acc_x += x
                acc_y += y
                acc_z += z

    return [acc_x / (Nx * Ny * Nz), acc_y / (Nx * Ny * Nz), acc_z / (Nx * Ny * Nz)]

def by_groups(kernel, size=16):
    """
    Run a trajectory kernel on small groups of trajectories, same results.

    The kernels read all trajectories at one time point: a small group stored in
    Fortran order keeps these values side by side in the processor's fast memory.
    """
    def run(funct, n_points, n_trajectories, *quantities):
        return np.concatenate([
            kernel(funct, n_points, min(size, n_trajectories - i),
                   *(np.asfortranarray(q[i:i + size]) for q in quantities))
            for i in range(0, n_trajectories, size)
        ], axis=-2)
    return run

@by_groups
@njit(parallel=True)
def calc_source_with_numba_traj(funct, n_points, n_trajectories, *quantities):
    acc = np.zeros((n_trajectories, n_points))
    for dl in prange(n_points):
        for t in prange(n_points):
            tp = t + (n_points + dl) - n_points * (t + n_points + dl >= 2 * n_points)
            acc[:,dl] += funct(t, tp, *quantities)

    return acc / n_points

@by_groups
@njit(parallel=True)
def calc_flux_with_numba_traj(funct, n_points, n_trajectories, *quantities):
    acc = np.zeros((3, n_trajectories, n_points))  # 3 for x, y, z components
    for dl in prange(n_points):
        for t in prange(n_points):
            tp = t + (n_points + dl) - n_points * (t + n_points + dl >= 2 * n_points)
            x, y, z = funct(t, tp, *quantities)
            acc[0,:,dl] += x
            acc[1,:,dl] += y
            acc[2,:,dl] += z

    return acc / n_points

# Measured signals are not periodic: only the pairs inside the signal are averaged.
@by_groups
@njit(parallel=True)
def calc_source_with_numba_traj_open(funct, n_points, n_trajectories, *quantities):
    acc = np.zeros((n_trajectories, n_points))
    for dl in prange(n_points):
        for t in range(n_points - dl):
            acc[:,dl] += funct(t, t + n_points + dl, *quantities)
        acc[:,dl] /= n_points - dl

    return acc

@by_groups
@njit(parallel=True)
def calc_flux_with_numba_traj_open(funct, n_points, n_trajectories, *quantities):
    acc = np.zeros((3, n_trajectories, n_points))  # 3 for x, y, z components
    for dl in prange(n_points):
        for t in range(n_points - dl):
            x, y, z = funct(t, t + n_points + dl, *quantities)
            acc[0,:,dl] += x
            acc[1,:,dl] += y
            acc[2,:,dl] += z
        acc[:,:,dl] /= n_points - dl

    return acc

def lowpass_by_lag(n_points, *quantities, order=4):
    """
    For each lag dl, yield (dl, quantities low-pass filtered at the scale dl).

    Same gain as scipy's filtfilt with a Butterworth filter, but each lag starts
    from the original data and the signals are periodic. Each quantity has shape
    (n_trajectories, 2*n_points): two signals of n_points one after the other.
    """
    workers = get_num_threads()
    spectra = [sfft.rfft(q.reshape(len(q), 2, n_points), axis=-1, workers=workers) for q in quantities]
    freq = np.tan(np.pi * sfft.rfftfreq(n_points))
    for dl in range(n_points):
        cutoff = np.tan(np.pi / max(dl, 3))
        gain = 1 / (1 + (freq / cutoff)**(2 * order))
        yield dl, [sfft.irfft(s * gain, n=n_points, axis=-1, workers=workers).reshape(len(s), -1) for s in spectra]

@njit(parallel=True)
def calc_source_with_numba_traj_filter(funct, dl, n_points, n_trajectories, *quantities):
    acc = np.zeros((n_trajectories))
    for t in prange(n_points):
        tp = t + (n_points + dl) - n_points * (t + n_points + dl >= 2 * n_points)
        acc += funct(t, tp, *quantities)

    return acc / n_points

@njit(parallel=True)
def calc_flux_with_numba_traj_filter(funct, dl, n_points, n_trajectories, *quantities):
    # One whole array per component: numba only sums safely across threads on whole arrays
    acc_x = np.zeros(n_trajectories)
    acc_y = np.zeros(n_trajectories)
    acc_z = np.zeros(n_trajectories)
    for t in prange(n_points):
        tp = t + (n_points + dl) - n_points * (t + n_points + dl >= 2 * n_points)
        x, y, z = funct(t, tp, *quantities)
        acc_x += x
        acc_y += y
        acc_z += z
    acc = np.empty((3, n_trajectories))
    acc[0,:] = acc_x
    acc[1,:] = acc_y
    acc[2,:] = acc_z
    return acc / n_points

@njit(parallel=True)
def calc_source_with_numba_traj_split(funct, n_points, n_trajectories, *quantities):
    acc = np.zeros((9, n_trajectories, n_points))
    for dl in prange(n_points):
        for t in prange(n_points):
            tp = t + (n_points + dl) - n_points * (t + n_points + dl >= 2 * n_points)
            xx, xy, xz, yx, yy, yz, zx, zy, zz = funct(t, tp, *quantities)
            acc[0,:,dl] += xx
            acc[1,:,dl] += xy
            acc[2,:,dl] += xz
            acc[3,:,dl] += yx
            acc[4,:,dl] += yy
            acc[5,:,dl] += yz
            acc[6,:,dl] += zx
            acc[7,:,dl] += zy
            acc[8,:,dl] += zz

    return acc / n_points
