"""Production-464224 continuum prescription for a fixed physical aperture."""
from pathlib import Path
import sys
import numpy as np
from astropy.table import Table
from astropy.io import fits

def adaptive_groups(z, richness, target):
    """Balanced recursive rectangles; split only between distinct coordinates."""
    coords = np.column_stack([z, np.log(richness)])
    scale = np.diff(np.percentile(coords, [25,75], axis=0), axis=0)[0]
    scale = np.where(scale > 0, scale, 1)
    leaves = []
    bounds = np.array([coords.min(axis=0),coords.max(axis=0)])
    def split(index, count, box):
        if count <= 1:
            leaves.append((index,box)); return
        axes = np.argsort(np.ptp(coords[index],axis=0)/scale)[::-1]
        left_count = count//2
        for axis in axes:
            order = index[np.argsort(coords[index,axis],kind='stable')]
            possible = np.flatnonzero(np.diff(coords[order,axis])>0)+1
            possible = possible[(possible>=left_count)&(possible<=len(index)-(count-left_count))]
            if not len(possible): continue
            cut = possible[np.argmin(abs(possible-len(index)*left_count/count))]
            edge = (coords[order[cut-1],axis]+coords[order[cut],axis])/2
            lb,rb = box.copy(),box.copy();lb[1,axis]=edge;rb[0,axis]=edge
            split(order[:cut],left_count,lb);split(order[cut:],count-left_count,rb)
            return
        leaves.append((index,box))
    split(np.arange(len(z)),max(1,int(np.floor(len(z)/target+.5))),bounds)
    return leaves



def evaluate_unbinned_continuum(model, offsets):
    """Completeness-weighted continuum per cluster per unit normalized offset."""
    return np.exp(np.polynomial.chebyshev.chebval(
        np.asarray(offsets) / model['limit'], model['coefficients']))


def integrate_unbinned_continuum(model, lower, upper):
    """Integrate the positive continuum, independently of display histogram bins."""
    if not -model['limit'] <= lower < upper <= model['limit']:
        raise ValueError('Integration interval must lie inside the fitted window')
    nodes, weights = np.polynomial.legendre.leggauss(128)
    x = (upper + lower)/2 + nodes*(upper-lower)/2
    return float(np.dot(weights, evaluate_unbinned_continuum(model, x))*(upper-lower)/2)


def fit_unbinned_continuum(offsets, weights, n_clusters, limit=.1,
                          excluded=.02, degree=3):
    """Fit a positive log-Chebyshev intensity to weighted individual offsets.

    Profile out normalization in the weighted point-process pseudo-likelihood.
    No histogram or smoothing enters the fit. Weights include fiber completeness and cluster LF.
    The caller supplies all eligible parent clusters, including zero-count
    clusters. Formal Poisson parameter errors are deliberately not reported.
    """
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    x, w = np.asarray(offsets, float), np.asarray(weights, float)
    if (x.ndim != 1 or x.shape != w.shape or n_clusters <= 0
            or not 0 < excluded < limit or not 1 <= degree <= 6):
        raise ValueError('Invalid unbinned continuum inputs')
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(w) | (w <= 0)):
        raise ValueError('Offsets and positive completeness weights must be finite')
    side = (np.abs(x) > excluded) & (np.abs(x) <= limit)
    if np.count_nonzero(side) <= degree or not np.any(x[side] < 0) or not np.any(x[side] > 0):
        raise ValueError('Need populated sidebands on both sides')
    x, w = x[side], w[side]
    total = w.sum()
    observed = (np.polynomial.chebyshev.chebvander(x/limit, degree)[:, 1:]
                * w[:, None]).sum(axis=0)/total
    nodes, quad = np.polynomial.legendre.leggauss(128)
    intervals = [(-limit, -excluded), (excluded, limit)]
    qx = np.concatenate([(a+b)/2+nodes*(b-a)/2 for a,b in intervals])
    qw = np.concatenate([quad*(b-a)/2 for a,b in intervals])
    basis = np.polynomial.chebyshev.chebvander(qx/limit, degree)[:, 1:]

    def objective(theta):
        terms = np.log(qw) + basis @ theta
        log_integral = logsumexp(terms)
        probability = np.exp(terms-log_integral)
        return log_integral-observed @ theta, probability @ basis-observed

    result = minimize(objective, np.zeros(degree), jac=True, method='BFGS',
                      options={'gtol': 1e-9, 'maxiter': 1000})
    if not np.isfinite(result.fun) or np.max(np.abs(result.jac)) > 1e-6:
        raise RuntimeError(f'Unbinned continuum fit failed: {result.message}')
    log_integral = logsumexp(np.log(qw)+basis @ result.x)
    intercept = np.log(total/n_clusters)-log_integral
    model = dict(coefficients=[float(intercept), *result.x.tolist()],
                 limit=float(limit), excluded=float(excluded), degree=int(degree),
                 n_clusters=int(n_clusters), sideband_rows=int(len(x)),
                 sideband_weight=float(total),
                 max_gradient=float(np.max(np.abs(result.jac))),
                 method='Fiber and cluster-LF weighted unbinned pseudo-likelihood')
    prediction = n_clusters * sum(integrate_unbinned_continuum(model,a,b) for a,b in intervals)
    if not np.isclose(prediction, total, rtol=1e-7):
        raise RuntimeError('Sideband normalization failed')
    return model




def main(d):
    repo=Path(__file__).resolve().parents[1]
    c=Table.read(d/'matched_precontinuum_cluster_coverage.fits')
    c=c[c['COVERAGE_ACCEPTED']]; c.sort('ID')
    with fits.open(repo/'catalogs/dr8_run_redmapper_v5.10_lgt5_catalog.fit') as h:
        a=h[1].data; order=np.argsort(a['MEM_MATCH_ID']); idx=order[np.searchsorted(a['MEM_MATCH_ID'][order],c['ID'])]
        assert np.array_equal(a['MEM_MATCH_ID'][idx],c['ID'])
        c['LAMBDA']=a['LAMBDA_CHISQ'][idx]
        s=a['BCG_SPEC_Z'][idx]; z=np.where((s>0)&(s<1),s,a['Z_LAMBDA'][idx])
        np.testing.assert_allclose(z,c['Z_SPEC_central'])
    c=c[c['LAMBDA']>5]; z=np.asarray(c['Z_SPEC_central']); rm=np.asarray(c['LAMBDA'])
    assert np.all((z>=1/6)&(z<3/11)&(c['GEOMETRIC_FRACTION']>=.8))
    area=np.pi*np.asarray(c['RM_APERTURE_DEG'])**2
    cov=np.asarray(c['GEOMETRIC_FRACTION']); exp=area*cov
    with fits.open(d/'matched_precontinuum.fits') as h:
        a=h[1].data; k=np.isin(a['ID'],c['ID']); g=np.searchsorted(c['ID'],a['ID'][k])
        x=np.asarray(a['DZ_CLUSTER'][k]); np.testing.assert_allclose(x,(a['Z_BGS'][k]-z[g])/(1+z[g]))
        w=a['COMP_WEIGHT'][k]*a['LF_WEIGHT'][k]
        good=(~a['IS_CENTRAL'][k].astype(bool))&(abs(x)<=.1)&(a['Z_BGS'][k]>=.05)&(a['Z_BGS'][k]<.4)
        x,w,g=x[good],w[good],g[good]
    signal=abs(x)<=.02
    total=np.bincount(g[signal],weights=w[signal],minlength=len(c))/cov
    np.testing.assert_allclose(c['RM_APERTURE_HMPC'],1.)
    pred=np.empty(len(c)); labels=np.empty(len(c),int)
    groups=adaptive_groups(z,rm,200)
    for j,(ix,_) in enumerate(groups): labels[ix]=j
    for j,(ix,_) in enumerate(groups):
        k=(labels[g]==j)&(w>0)
        model=fit_unbinned_continuum(x[k],w[k],len(ix),degree=4,limit=.1)
        pred[ix]=integrate_unbinned_continuum(model,-.02,.02)*area[ix]/exp[ix].mean()
    c['bin_200']=labels; c['continuum_200']=pred
    c['spec_total']=total; c['spec_corrected']=total-pred
    c['selected']=(total-pred>5)&(rm>20)
    c.write(d/'clusters_fixed1.fits',overwrite=False)
    print(f'Wrote {len(c)} continuum-subtracted clusters; {sum(c["selected"])} selected',flush=True)

if __name__=='__main__':
    main(Path(sys.argv[1]))
