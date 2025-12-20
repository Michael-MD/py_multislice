import corner
import numpy as np

def show_corner_plots(res_prior, res):

    samples = res.samples_equal()
    prior_samples = res_prior.samples_equal()

    fig = corner.corner(
        prior_samples,
        # weights=weights,
        # axes_scale=['linear', 'linear' , 'linear', 'linear', 'log', 'linear', 'linear'],
        # labels=['x0', 'y0', 'd', 'app', 'A', 'gamma', 'offset'],
        show_titles=True,
        title_fmt=".3f",
        color="tab:orange",
        levels=(1 - np.exp(-0.5), 1 - np.exp(-2), 1 - np.exp(-9 / 2.)),
    )

    corner.corner(
        samples,
        fig=fig,
        # weights=weights,
        # axes_scale=['linear', 'linear' , 'linear', 'linear', 'log', 'linear', 'linear'],
        # labels=['x0', 'y0', 'd', 'app', 'A', 'gamma', 'offset'],
        show_titles=True,
        title_fmt=".3f",
        color="tab:blue",
        levels=(1 - np.exp(-0.5), 1 - np.exp(-2), 1 - np.exp(-9 / 2.)),
    )
