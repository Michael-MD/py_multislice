from dsik_models import circular_tophat_convolved_with_lorentzian
import numpy as np


def calc_nb_fisher_information(
    r,
    gridshape,
    rsize,
    R,
    theta,
    model=circular_tophat_convolved_with_lorentzian,
    normalize_by_sum=False,
):
    
    # calculate numerical derivative wrt R (disk radius)
    dR = R/50

    disk_R = model(
        gridshape,
        rsize, 
        theta,
    )

    disk_RpdR = model(
        gridshape,
        rsize, 
        theta,
    )

    dmu_dR = (disk_RpdR - disk_R) / dR

    if normalize_by_sum:
        return np.sum(
            dmu_dR**2 / (
                (disk_R / np.sum(disk_R)) # normalize by sum or max
                * (1 + disk_R/r)
            )
        )
    else:
        return np.sum(
            dmu_dR**2 / (
                (disk_R / np.max(disk_R)) # normalize by sum or max
                * (1 + disk_R/r)
            )
        )



def calc_cramer_rao_bound(
    r,
    gridshape,
    rsize,
    R,
    theta,
    normalize_by_sum=False,
):
    
    I_R = calc_nb_fisher_information(
        r=r,
        gridshape=gridshape,
        rsize=rsize,
        R=R,
        theta=theta,
        normalize_by_sum=normalize_by_sum,
    )

    return 1 / I_R