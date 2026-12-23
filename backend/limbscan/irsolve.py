"""Smoothing over a mesh on the GPU: (diag(c) + mu L^2) x = b by cuDSS, analysed once for all values of c and mu (0.4 s of the 0.43 a
240k-vertex arm takes), and light smoothing (1 + mu L)^-1, (1 + mu L^2)^-1 by a few Chebyshev steps, no factor at all."""
import torch
import torch.nn.functional as tF

import irshape


def laplacian(F, n):
    """The mesh's graph Laplacian over its mean neighbour count (sparse, symmetric), and over each vertex's own count (CSR: every
    vertex less the mean of its neighbours; eigenvalues 0..2, whatever the mesh)."""
    e = torch.cat([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = torch.cat([e, e.flip(1)])
    k = torch.unique(e[:, 0] * n + e[:, 1])
    i, j = k // n, k % n
    one = torch.ones(len(i), device=F.device)
    d = torch.zeros(n, device=F.device).index_add_(0, i, one).clamp(min=1)
    r = torch.arange(n, device=F.device)
    ij = torch.stack([torch.cat([i, r]), torch.cat([j, r])])
    L = torch.sparse_coo_tensor(ij, torch.cat([-one, d]) / d.mean(), (n, n)).coalesce()
    return L, torch.sparse_coo_tensor(ij, torch.cat([-one / d[i], torch.ones(n, device=F.device)]), (n, n)).coalesce().to_sparse_csr()


class Mesh:
    """The smoothing operators of one mesh."""

    def __init__(self, F, n):
        self.n = n
        self._L, self.L = laplacian(F, n)
        self._B, self._s = None, None

    def smooth(self, x, mu, power, steps):
        """(1 + mu L^power)^-1 x (L: the second of laplacian's), within ~1 % of what it takes off."""
        def A(u):
            y = torch.sparse.mm(self.L, u)
            return u + mu * (y if power == 1 else torch.sparse.mm(self.L, y))
        lo, hi = 1.0, 1.0 + mu * 2.0 ** power
        th, de = (hi + lo) / 2, (hi - lo) / 2
        si = th / de
        rho, u, r = 1 / si, x.clone(), None
        r = x - A(u)
        d = r / th
        for _ in range(steps):
            u += d
            r -= A(d)
            q = 1 / (2 * si - rho)
            d = q * rho * d + 2 * q / de * r
            rho = q
        return u + d

    def factor(self, c, mu):
        """Makes ready to solve (diag(c) + mu L^2) x = b."""
        if irshape.SOLVER != 'cudss' or irshape._DSS is False or self._s is False:
            return self._other(c, mu)
        if self._s is None:
            try:
                self._plan(c, mu)
                return
            except Exception as e:  # noqa: BLE001  (no nvmath / cuDSS in the image)
                print(f'[shape] no cuDSS ({str(e)[:200]}): cholespy', flush=True)
                self._s = False
                return self._other(c, mu)
        v = self.A.values()
        torch.mul(self.b0, mu, out=v)
        v[self.dg] += c
        self._s.factorize()

    def _square(self):
        if self._B is None:
            self._B = torch.sparse.mm(self._L, self._L).coalesce()
        return self._B

    def _plan(self, c, mu):
        from nvmath.sparse.advanced import (DirectSolver, DirectSolverMatrixType, DirectSolverMatrixViewType,
                                            DirectSolverOptions)
        import weakref
        B = self._square()
        ij, v = B.indices(), B.values()
        low = ij[0] >= ij[1]
        A = torch.sparse_coo_tensor(ij[:, low], v[low], B.shape).coalesce()
        i, j = A.indices()
        self.dg = torch.nonzero(i == j)[:, 0]
        self.b0 = A.values().clone()
        A = A.to_sparse_csr()
        val = self.b0 * mu
        val[self.dg] += c
        self.A = torch.sparse_csr_tensor(A.crow_indices().int(), A.col_indices().int(), val, B.shape)
        self.x = torch.zeros(3, self.n, device=v.device).T  # (column-major, as cuDSS takes it)
        s = DirectSolver(self.A, self.x, options=DirectSolverOptions(
            sparse_system_type=DirectSolverMatrixType.SPD, sparse_system_view=DirectSolverMatrixViewType.LOWER))
        weakref.finalize(self, s.free).atexit = False
        s.plan()
        s.factorize()
        self._s = s

    def _other(self, c, mu):
        B, r = self._square(), torch.arange(self.n, device=c.device)
        self.S = irshape.solver(torch.sparse_coo_tensor(torch.cat([B.indices(), torch.stack([r, r])], 1),
                                                        torch.cat([B.values() * mu, c]), B.shape).coalesce())

    def solve(self, b):
        """x for one to three columns b."""
        k = 1 if b.dim() == 1 else b.shape[1]
        b = tF.pad(b.reshape(self.n, k), (0, 3 - k))
        if self._s:
            self.x.copy_(b)
            x = self._s.solve()
        else:
            x = self.S.solve(b.contiguous())
        return x[:, 0].contiguous() if k == 1 else x[:, :k].contiguous()
