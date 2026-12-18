"""Error cone for a shift arrow on the map: the confidence ellipse of the mean shift, placed at the arrowhead, joined
to the arrow's tail by its two tangent lines (the convex hull of the tail and the ellipse). The ellipse is the
uncertainty in where the arrow ends; the cone's opening angle is the uncertainty in its direction.

    from cone import cone
    cone(ax, tail, diffs=paired_differences)          # paired (same personas/orders at both ends): n x 2 array
    cone(ax, tail, a=points_at_tail, b=points_at_head) # unpaired: cov(a)/n_a + cov(b)/n_b

`tail` is where the arrow is drawn from (usually the mean of `a`); the ellipse is centred at tail + mean shift.
"""
import numpy as np


def shift_and_cov(diffs=None, a=None, b=None):
    if diffs is not None:
        d = np.asarray(diffs, float)
        d = d[~np.isnan(d).any(axis=1)]
        return d.mean(0), np.cov(d.T) / len(d)
    a, b = (np.asarray(p, float) for p in (a, b))
    a, b = a[~np.isnan(a).any(axis=1)], b[~np.isnan(b).any(axis=1)]
    return b.mean(0) - a.mean(0), np.cov(a.T) / len(a) + np.cov(b.T) / len(b)


def cone(ax, tail, diffs=None, a=None, b=None, level=0.89, n=200, color="#2B2A27", alpha=0.15, edge=True,
         zorder=1):
    """Shade the error cone; returns (shift, covariance of the mean shift)."""
    from scipy.spatial import ConvexHull
    from scipy.stats import chi2
    mu, cov = shift_and_cov(diffs, a, b)
    w, v = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, n)
    ell = np.asarray(tail, float) + mu + (v @ (np.sqrt(np.clip(w, 0, None) * chi2.ppf(level, 2))[:, None]
                                                 * np.vstack([np.cos(t), np.sin(t)]))).T
    pts = np.vstack([tail, ell])
    hull = pts[ConvexHull(pts).vertices]
    ax.fill(hull[:, 0], hull[:, 1], lw=0, color=color, alpha=alpha, zorder=zorder)
    if edge:
        ax.plot(ell[:, 0], ell[:, 1], lw=0.8, color=color, alpha=min(1, alpha * 4), zorder=zorder)
    return mu, cov
