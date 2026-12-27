"""Single-temperature positive conditional spectra. CPU NumPy/SciPy API."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def features(x):
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Supply a finite nonempty matrix of row features")
    return x


def weights(energy, delta):
    """Normalized direct weights and empirical effective count."""
    e = np.asarray(energy, float)
    if e.ndim != 1 or not e.size or not np.isfinite(e).all() or not np.isfinite(delta):
        raise ValueError("Invalid energies or temperature shift")
    w = softmax(-delta * (e-e.mean()))
    return w, float(1/(w@w))


class Fit:
    """Small deterministic full-batch network for normalized count or real targets."""
    def __init__(self, x, y, freq, seed, hidden=12, regression=False, penalty=.001, maxiter=120):
        self.mu = x.mean(0)
        self.sd = np.maximum(x.std(0), 1.e-8)
        x = (x-self.mu)/self.sd
        h, p, k = hidden, x.shape[1], y.shape[1]
        self.shapes = [(p,h),(h,),(h,k),(k,)] if h else [(p,k),(k,)]
        rng = np.random.default_rng(seed)
        theta = np.concatenate([rng.normal(0, .45/np.sqrt(s[0]), s).ravel()
                                if len(s)>1 else np.zeros(s) for s in self.shapes])
        f = freq[:,None]/freq.sum()

        def loss(z):
            pars = self.unpack(z)
            a, b = pars[-2:]
            v = np.tanh(x@pars[0]+pars[1]) if h else x
            logits = v@a+b
            if regression:
                err = logits-y
                grad = f*err
                value = .5*np.sum(grad*err)
            else:
                logp = logits-logsumexp(logits, axis=1, keepdims=True)
                grad = f*(np.exp(logp)-y)
                value = -np.sum(f*y*logp)
            parts = [v.T@grad, grad.sum(0)]
            if h:
                back = (grad@a.T)*(1-v*v)
                parts = [x.T@back, back.sum(0)] + parts
            g = np.concatenate([t.ravel() for t in parts])
            return value + penalty*(z@z)/2, g+penalty*z

        out = minimize(loss, theta, jac=True, method='L-BFGS-B',
                       options={'maxiter':maxiter, 'ftol':1.e-9})
        if not np.isfinite(out.fun):
            raise FloatingPointError('Nonfinite objective')
        self.pars = self.unpack(out.x)
        self.status = int(out.status)

    def unpack(self, z):
        i, result = 0, []
        for shape in self.shapes:
            j = i+int(np.prod(shape))
            result.append(z[i:j].reshape(shape))
            i = j
        return result

    def predict(self, x):
        v = (features(x)-self.mu)/self.sd
        a = self.pars
        if len(a)==4:
            v = np.tanh(v@a[0]+a[1])
        return v@a[-2]+a[-1]


class Spectrum:
    """P(E|x) on supplied levels or an empirical grid. Grid extremes are not bounds."""
    def __init__(self, x, energy, levels=None, seed=200, hidden=12, bins=40, maxiter=120):
        x, e = features(x), np.asarray(energy, float)
        if e.shape != (len(x),) or not np.isfinite(e).all():
            raise ValueError('One finite energy per row required')
        if levels is None:
            levels = np.unique(np.linspace(e.min(), e.max(), bins))
        self.levels = g = np.asarray(levels, float)
        if (g.ndim!=1 or not g.size or not np.isfinite(g).all()
                or np.any(np.diff(g)<=0) or e.min()<g[0] or e.max()>g[-1]):
            raise ValueError('Grid must be increasing and span the training energies')
        j = np.searchsorted((g[:-1]+g[1:])/2, e)
        u, idx, count = np.unique(x, axis=0, return_inverse=True, return_counts=True)
        y = np.zeros((len(u), len(g)))
        np.add.at(y, (idx.ravel(),j), 1.)
        self.net = Fit(u, y/count[:,None], count, seed, hidden, maxiter=maxiter)

    def mass(self, x):
        return softmax(self.net.predict(x), axis=1)

    def logfactor(self, x, delta):
        z = self.net.predict(x)
        return logsumexp(z-delta*self.levels, axis=1)-logsumexp(z, axis=1)

    def probability(self, x, event, delta, reference=None):
        """Event probabilities for matched draws or a weighted reference grid."""
        l = self.logfactor(x, delta)
        a = np.asarray(event)
        if a.shape != l.shape or not np.isin(a, [0,1]).all():
            raise ValueError('One binary event per row required')
        if reference is not None:
            p = np.asarray(reference, float)
            if p.shape != l.shape or np.any(p<0) or not np.isclose(p.sum(),1):
                raise ValueError('Provide normalized reference masses')
            l = l + np.log(p, out=np.full_like(p, -np.inf), where=p>0)
        return float(softmax(l)@a)


class Query:
    """Single-reference direct neural regression on synthetic tilt queries."""
    def __init__(self, x, e, seed, grid, maxiter=120):
        x, e = features(x), np.asarray(e, float)
        self.offset = e.mean()
        u, idx, count = np.unique(x, axis=0, return_inverse=True, return_counts=True)
        inputs, targets = [], []

        for d in grid:
            # Squared loss estimates the conditional mean of normalized weights.
            w = softmax(-d*(e-self.offset))*len(e)
            y = np.bincount(idx.ravel(), w)/count
            inputs.append(np.column_stack([u,np.full(len(u), d)]))
            targets.append(y)
        self.net = Fit(np.vstack(inputs), np.concatenate(targets)[:,None],
                       np.tile(count,len(grid)), seed, regression=True, maxiter=maxiter)

    def logfactor(self, x, d):
        z = self.net.predict(np.column_stack([x, np.full(len(x),d)]))[:,0]
        return np.log(np.maximum(z,1.e-8))
