"""Numerical checks for "Affine homogeneous spaces: differential geometry" (draft 4).

Adapted from Claude's original referee checks for draft 1. This version
adds a check for the round sphere, uses the normalized L of Section 8
and writes r for the Grassmannian rank in Section 9.

All calculations use the data and formulas in this script. No input files
are needed. Random tests use the fixed seed 7.

Run:  python3 differential_checks.py
Prints one OK/FAIL line per check and a final count.  Needs numpy only.
"""
import itertools
from math import comb, acosh, tanh, cosh
import numpy as np

rng = np.random.default_rng(7)
results = []


def report(name, ok, detail=""):
    results.append(bool(ok))
    print(("OK   " if ok else "FAIL ") + name + ("  [" + detail + "]" if detail else ""))


# =====================================================================
# Section 1: the sphere with first positive eigenvalue 1
# =====================================================================
s = np.poly1d([1.0, 0.0])
ok = True
for N in range(2, 13):
    Q2 = (N * s**2 - 1) / (N - 1)
    LQ2 = s * Q2.deriv() - (1 - s**2) * Q2.deriv(2) / (N - 1)
    lam2 = float(Q2.deriv()(1))
    ok &= abs(Q2(1) - 1) < 1e-12 and abs(lam2 - 2 * N / (N - 1)) < 1e-12
    ok &= np.allclose(LQ2.coeffs, (lam2 * Q2).coeffs, atol=1e-12, rtol=0)
report("Sec 1: normalized sphere L Q_2 = Q_2'(1) Q_2, Q_2'(1) = 2N/(N-1), N=2..12", ok)

# =====================================================================
# Section 4: the square, and the circle example
# =====================================================================
f = np.array([1.0, 0, 0, 0])
alt = np.array([1.0, -1, 1, -1])
Lsq = lambda g: (np.mean(g * alt) / np.mean(alt * alt)) * alt
gam = 0.5 * (Lsq(f) * f + f * Lsq(f) - Lsq(f * f))
report("Sec 4: projection on (1,-1,1,-1) gives Gamma(f,f) = -1/8 at the opposite vertex", abs(gam[2] + 1 / 8) < 1e-12)
ok = True
for i, j in itertools.product(range(-4, 5), repeat=2):
    ok &= (i * i + j * j - (j - i) ** 2) / 2 == i * j
    b = (abs(i) + abs(j) - abs(j - i)) / 2
    ok &= b == (min(i, j) if i > 0 and j > 0 else (-max(i, j) if i < 0 and j < 0 else 0))
report("Sec 4: circle examples, b_ij = ij for n^2 and min(i,j) / 0 for |n|", ok)

# =====================================================================
# Section 8: SU_q(2), in a direct sum of the representations pi_lambda
# (several phases lambda, so that the model is faithful on low degrees)
# =====================================================================
q = 0.63
NM, CUT = 40, 18
PHASES = [np.exp(1j * t) for t in np.linspace(0.3, 6.0, 17)]


def rep_matrices(lam):
    A = np.zeros((NM, NM), complex)
    C = np.zeros((NM, NM), complex)
    for m in range(NM):
        C[m, m] = lam * q ** m
        if m >= 1:
            A[m - 1, m] = np.sqrt(1 - q ** (2 * m))
    return {"a": A, "A": A.conj().T, "c": C, "C": C.conj().T}


REPS = [rep_matrices(l) for l in PHASES]
deg = {"a": 1, "c": 1, "A": -1, "C": -1}
STAR = {"a": "A", "A": "a", "c": "C", "C": "c"}
Dgen = {"a": {("C",): -q}, "c": {("A",): 1.0}, "A": {}, "C": {}}        # D x = y, D y = 0
Egen = {"a": {}, "c": {}, "C": {("a",): -1 / q}, "A": {("c",): 1.0}}    # E x = 0, E y = x


def add(P, Q, s=1.0):
    out = dict(P)
    for w, c in Q.items():
        out[w] = out.get(w, 0) + s * c
    return {w: c for w, c in out.items() if abs(c) > 1e-14}


def scal(P, s):
    return {w: s * c for w, c in P.items()}


def mul(P, Q):
    out = {}
    for w1, c1 in P.items():
        for w2, c2 in Q.items():
            out[w1 + w2] = out.get(w1 + w2, 0) + c1 * c2
    return out


def star(P):
    return {tuple(STAR[x] for x in reversed(w)): np.conj(c) for w, c in P.items()}


def wdeg(w):
    return sum(deg[x] for x in w)


def apply(gen, P):
    """T(fg) = (Tf) q^{-deg g} g + f Tg, extended to words"""
    out = {}
    for w, c in P.items():
        for i, x in enumerate(w):
            tail = w[i + 1:]
            fac = q ** (-wdeg(tail))
            for v, cv in gen[x].items():
                nw = w[:i] + v + tail
                out[nw] = out.get(nw, 0) + c * cv * fac
    return {w: c for w, c in out.items() if abs(c) > 1e-14}


Dop = lambda P: apply(Dgen, P)
Eop = lambda P: apply(Egen, P)
q2 = q + 1 / q  # [2]_q, the degree-one eigenvalue before normalization
Lq = lambda P: scal(Eop(Dop(P)), 1 / (q * q2))


def ev(P):
    blocks = []
    for R in REPS:
        M = np.zeros((NM, NM), complex)
        for w, c in P.items():
            prod = np.eye(NM, dtype=complex)
            for x in w:
                prod = prod @ R[x]
            M += c * prod
        blocks.append(M[:CUT, :CUT])
    return np.array(blocks)


def close(P, Q):
    return np.allclose(ev(P), ev(Q), atol=1e-9)


W = lambda s: {tuple(s): 1.0}
one = {(): 1.0}
rels = [add(W("ac"), W("ca"), -q), add(W("aC"), W("Ca"), -q), add(W("cC"), W("Cc"), -1),
        add(add(W("Aa"), W("Cc")), one, -1), add(add(W("aA"), W("cC"), q * q), one, -1)]
report("Sec 8: the defining relations hold in the model", all(close(r, {}) for r in rels))
report("Sec 8: the model separates c^2 and cc* (faithfulness on phases)", not close(W("cc"), W("cC")))
ok = True
for r in rels:
    for T in (Dop, Eop):
        for left, right in [("a", "c"), ("C", "A"), ("", ""), ("cA", "a")]:
            ok &= close(T(mul(mul(W(left), r), W(right))), {})
report("Sec 8 Prop 8.1: D and E preserve the defining ideal (tested on words.rel.words)", ok)
report("Sec 8 Prop 8.1: Db = -q^2 c*^2, Db* = q a*^2, Eb = -a^2/q, Eb* = c^2",
       close(Dop(W("aC")), scal(W("CC"), -q * q)) and close(Dop(W("cA")), scal(W("AA"), q))
       and close(Eop(W("aC")), scal(W("aa"), -1 / q)) and close(Eop(W("cA")), W("cc")))
cn = lambda n: (1 - q ** (-2 * n)) / (1 - q ** (-2))
ok = True
for w in ["a", "A", "ac", "aaC", "AC", "cAAC", "acaA", "CCA", "aacc"]:
    lhs = add(Eop(Dop(W(w))), Dop(Eop(W(w))), -q * q)
    ok &= close(lhs, scal(W(w), cn(wdeg(w))))
report("Sec 8: (ED - q^2 DE) f = c_n f, degrees -3..4", ok)
ok = True
for w in ["a", "c", "A", "C", "ac", "aC", "Aac", "cAc"]:
    n = wdeg(w)
    ok &= close(star(Dop(W(w))), scal(Eop(star(W(w))), -q ** (2 - n)))
    ok &= close(star(Eop(W(w))), scal(Dop(star(W(w))), -q ** (-2 - n)))
report("Sec 8: (Df)* = -q^{2-n} E(f*), (Ef)* = -q^{-2-n} D(f*)", ok)
ok = True
for n, w in [(1, "a"), (-1, "C"), (2, "ac"), (-2, "AC"), (3, "aac")]:
    f_ = W(w)
    # curvature of nabla_n: q^n(E v - q^2 D w) with (v,w) = q^n (Df, Ef), compared with q^{n+1}[n] f
    v, w2 = scal(Dop(f_), q ** n), scal(Eop(f_), q ** n)
    curv = scal(add(Eop(v), Dop(w2), -q * q), q ** n)
    qn = (q ** n - q ** (-n)) / (q - 1 / q)
    ok &= close(curv, scal(f_, q ** (n + 1) * qn))
report("Sec 8 Prop 8.3: nabla_n^2 = q^{n+1}[n]_q omega, n = -2..3", ok)
t, b = W("cC"), W("aC")
report("Sec 8: L t = t - 1/(1+q^2), L b = b",
       close(Lq(t), add(t, one, -1 / (1 + q * q))) and close(Lq(b), b))
ok = True
for fw, gw in [("aC", "cC"), ("cA", "aC"), ("cCcC", "aCcA"), ("aCaC", "cA")]:
    f_, g_ = W(fw), W(gw)
    lhs = add(add(mul(star(Lq(f_)), g_), mul(star(f_), Lq(g_))), Lq(mul(star(f_), g_)), -1)
    rhs = add(scal(mul(star(Dop(f_)), Dop(g_)), 1 / q), scal(mul(star(Eop(f_)), Eop(g_)), q))
    ok &= close(scal(lhs, q2), rhs)
report("Sec 8: [2]_q (L(f)*g + f*L(g) - L(f*g)) = q^-1 (Df)*Dg + q (Ef)*Eg", ok)
qn = lambda n: (q ** n - q ** (-n)) / (q - 1 / q)
ok = True
for r in (2, 3, 4):
    for j in range(r + 1):
        v = W("a" * (r - j) + "c" * j)
        for jj in range(1, r + 1):
            Dj = v
            for _ in range(jj):
                Dj = Dop(Dj)
            Djm = v
            for _ in range(jj - 1):
                Djm = Dop(Djm)
            ok &= close(Eop(Dj), scal(Djm, q ** (2 * jj - 1 - r) * qn(jj) * qn(r - jj + 1)))
report("Sec 8 Thm 8.4: E D^j v = q^{2j-1-r}[j][r-j+1] D^{j-1} v, r <= 4", ok)
ok = True
for k in (1, 2, 3):
    for j in range(2 * k + 1):
        P = W("a" * (2 * k - j) + "c" * j)
        for _ in range(k):
            P = Dop(P)
        ok &= close(Lq(P), scal(P, qn(k) * qn(k + 1) / qn(2))) and not close(P, {})
report("Sec 8 Thm 8.4: L D^k(a^{2k-j}c^j) = ([k][k+1]/[2]) D^k(...) != 0, k <= 3", ok)
ok = True
for m in (1, 2, 3, 4):
    rhs = add(scal(W("cC" * m), qn(m) * qn(m + 1)), scal(W("cC" * (m - 1)), -qn(m) ** 2 / q))
    ok &= close(scal(Lq(W("cC" * m)), q2), rhs)
report("Sec 8: [2]_q L(t^m) = [m][m+1] t^m - q^-1 [m]^2 t^{m-1}, m <= 4", ok)
hq = lambda m: (1 - q * q) * sum(q ** (2 * k) * q ** (2 * k * m) for k in range(400))
report("Sec 8: h(t^m) = (1-q^2)/(1-q^{2m+2}) satisfies the recursion from hL = 0",
       all(abs(hq(m) - (1 - q * q) / (1 - q ** (2 * m + 2))) < 1e-12 and
           abs(hq(m) - qn(m) / (q * qn(m + 1)) * hq(m - 1)) < 1e-12 for m in range(1, 6)))
report("Sec 8: h(t) = 1/(1+q^2), h(aa*) = 1/(1+q^2), h(a*a) = q^2/(1+q^2)",
       abs(hq(1) - 1 / (1 + q * q)) < 1e-12 and abs(1 - q * q * hq(1) - 1 / (1 + q * q)) < 1e-12
       and abs(1 - hq(1) - q * q / (1 + q * q)) < 1e-12)

# =====================================================================
# Section 9: free Grassmannians, computed at classical points of O_N
# =====================================================================
def caps_matrix(Nd, n):
    rows = []
    for i in range(n - 1):
        T = np.zeros((Nd ** (n - 2), Nd ** n))
        for idx in itertools.product(range(Nd), repeat=n):
            if idx[i] == idx[i + 1]:
                out = idx[:i] + idx[i + 2:]
                r = np.ravel_multi_index(out, (Nd,) * (n - 2)) if n > 2 else 0
                T[r, np.ravel_multi_index(idx, (Nd,) * n)] = 1
        rows.append(T)
    return np.vstack(rows)


def project_V(vec, Nd, n):
    C = caps_matrix(Nd, n)
    y, *_ = np.linalg.lstsq(C @ C.T, C @ vec, rcond=None)
    return vec - C.T @ y


def act(g, vec, n):
    T = vec.reshape((g.shape[0],) * n)
    for ax in range(n):
        T = np.moveaxis(np.tensordot(g, T, axes=([1], [ax])), 0, ax)
    return T.reshape(-1)


def U(n, z):
    if n == 0:
        return 1.0
    a0, a1 = 1.0, z
    for _ in range(n - 1):
        a0, a1 = a1, z * a1 - a0
    return a1


def gaps_formula(Nd, r, k):
    tt = acosh(Nd / 2)
    beta = (Nd - 2 * r) ** 2 / (r * (Nd - r) * (Nd * Nd - 4))
    return tanh((k + 1) * tt) / tanh(tt) / (1 - beta + beta * cosh(tt) ** 2 / cosh((k + 1) * tt) ** 2)


def simultaneous_rotation(Nd, r, th):
    m = min(r, Nd - r)
    g = np.eye(Nd)
    for i in range(m):
        p_, j_ = i, Nd - 1 - i            # p_ in the range of J, j_ in its kernel
        g[p_, p_] = g[j_, j_] = np.cos(th)
        g[p_, j_], g[j_, p_] = -np.sin(th), np.sin(th)
    return g


for Nd, r, kmax in [(3, 1, 3), (3, 2, 3), (4, 1, 3), (4, 2, 3), (5, 1, 2), (5, 2, 2)]:
    J = np.diag([1.0] * r + [0.0] * (Nd - r))
    dd = r * (Nd - r) / Nd
    zfun = lambda g: (np.trace(J @ g @ J @ g.T) - r * r / Nd) / dd
    Qs, ok_poly = [np.poly1d([1.0])], True
    for k in range(1, kmax + 1):
        v = J.reshape(-1)
        for _ in range(k - 1):
            v = np.kron(v, J.reshape(-1))
        xi = project_V(v, Nd, 2 * k)
        nrm = xi @ xi
        Zk = lambda g: act(g, xi, 2 * k) @ xi / nrm
        ths = np.linspace(0.05, 1.5, 3 * k + 3)
        zs = np.array([zfun(simultaneous_rotation(Nd, r, th)) for th in ths])
        vals = np.array([Zk(simultaneous_rotation(Nd, r, th)) for th in ths])
        Qk = np.poly1d(np.polyfit(zs, vals, k))
        ok_poly &= max(abs(Qk(zs) - vals)) < 1e-9 and abs(Qk(1) - 1) < 1e-9
        for _ in range(4):
            Hm = np.linalg.qr(rng.standard_normal((Nd, Nd)))[0]
            ok_poly &= abs(Zk(Hm) - Qk(zfun(Hm))) < 1e-8
        Qs.append(Qk)
    report(f"Sec 9 Prop 9.2: Z_k = Q_{{k,r}}(z), Q_{{k,r}}(1) = 1, N={Nd}, r={r}, k<={kmax}", ok_poly)
    lams = [Qk.deriv()(1) if Qk.order > 0 else 0.0 for Qk in Qs]
    gaps = [lams[k + 1] - lams[k] for k in range(kmax)]
    pred = [gaps_formula(Nd, r, k) for k in range(kmax)]
    report(f"Sec 9 Thm 9.4: gaps formula, N={Nd}, r={r}", np.allclose(gaps, pred, atol=1e-7),
           "gaps " + ", ".join(f"{g:.6f}" for g in gaps))
    tt = acosh(Nd / 2)
    beta = (Nd - 2 * r) ** 2 / (r * (Nd - r) * (Nd * Nd - 4))
    okb = True
    for k in range(1, kmax):
        target = (np.poly1d([1.0, 0.0]) * Qs[k]).coeffs[::-1]
        basis = [Qs[k + 1].coeffs[::-1], Qs[k].coeffs[::-1], Qs[k - 1].coeffs[::-1]]
        Mx = np.zeros((k + 2, 3))
        for col, cf in enumerate(basis):
            Mx[:len(cf), col] = cf
        ak, bk, ck = np.linalg.lstsq(Mx, np.pad(target, (0, k + 2 - len(target))), rcond=None)[0]
        okb &= abs(bk - beta * tanh(k * tt) * tanh((k + 1) * tt)) < 1e-7 and abs(ak + bk + ck - 1) < 1e-7
        if k == 1:
            okb &= abs(ck - 1 / U(2, Nd)) < 1e-7
            okb &= abs(bk - (Nd - 2 * r) ** 2 / ((Nd * Nd - 2) * r * (Nd - r))) < 1e-7
    report(f"Sec 9 Lemma 9.3: b_k = beta tanh(kt) tanh((k+1)t), and b_1, c_1, N={Nd}, r={r}", okb)

report("Sec 9: N=4 intrinsic eigenvalues on V_4: 25/11 (r=1), 15/7 (r=2)",
       abs(1 + gaps_formula(4, 1, 1) - 25 / 11) < 1e-12 and abs(1 + gaps_formula(4, 2, 1) - 15 / 7) < 1e-12)
U4, U2 = np.poly1d([1, 0, -3, 0, 1]), np.poly1d([1, 0, -1])
report("Sec 9: central eigenvalue ratio 435/209 and d_4 = 209",
       abs((U4.deriv()(4) / U4(4)) / (U2.deriv()(4) / U2(4)) - 435 / 209) < 1e-12 and U4(4) == 209)
ok = True
for Nd in range(3, 12):
    for k in range(0, 6):
        ok &= abs(sum(U(2 * j, Nd) for j in range(k + 1)) - U(k, Nd) ** 2) < 1e-6
        ok &= abs(sum((-1) ** (k - j) * U(2 * j, Nd) for j in range(k + 1)) - U(2 * k + 1, Nd) / Nd) < 1e-6
report("Sec 9: dimension identities sum d_{2j} = d_k^2 and alternating sum = d_{2k+1}/N", ok)
ok = True
for Nd in range(3, 13):
    for k in range(1, 6):
        g_ = [gaps_formula(Nd, r, k) for r in range(1, Nd // 2 + 1)]
        ok &= all(g_[i] > g_[i + 1] for i in range(len(g_) - 1))
    for r in range(1, Nd):
        g_ = [gaps_formula(Nd, r, k) for k in range(0, 6)]
        ok &= all(g_[i] < g_[i + 1] for i in range(5))
report("Sec 9 Thm 9.4: gaps increase in k, decrease strictly in r <= N/2 (N <= 12)", ok)
Nd, r = 4, 2
J = np.diag([1.0] * r + [0.0] * (Nd - r))
wv = np.zeros((Nd,) * 4)
for a_, b_ in itertools.product(range(r), repeat=2):
    wv[a_, b_, b_, a_] += 1
v1 = project_V(wv.reshape(-1), Nd, 4)
v2 = project_V(np.kron(J.reshape(-1), J.reshape(-1)), Nd, 4)
report("Sec 9: F_4(w) and F_4(J x J) independent (extra copy in the stabilizer quotient)",
       np.linalg.matrix_rank(np.vstack([v1, v2]), tol=1e-8) == 2)

# =====================================================================
# Section 10: rectangular orbits, dimensions of the word filtration
# =====================================================================
def nc_pairings(points, colors=None):
    points = list(points)
    if not points:
        yield []
        return
    a0 = points[0]
    for i in range(1, len(points), 2):
        if colors is not None and colors[a0] == colors[points[i]]:
            continue
        for p in nc_pairings(points[1:i], colors):
            for q_ in nc_pairings(points[i + 1:], colors):
                yield [(a0, points[i])] + p + q_


def join_blocks(p, q_, K):
    par = list(range(K))

    def fd(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for x, y in p + q_:
        par[fd(x)] = fd(y)
    return len({fd(x) for x in range(K)})


def delta_matrix(n_, K, P):
    D = np.zeros((n_ ** K, len(P)))
    for idx in itertools.product(range(n_), repeat=K):
        row = np.ravel_multi_index(idx, (n_,) * K)
        for c_, p in enumerate(P):
            D[row, c_] = all(idx[x] == idx[y] for x, y in p)
    return D


MOM = {}


def moments(M_, N_, r_, colors):
    """h(T^{e_1}_{p_1q_1} ... T^{e_K}_{p_Kq_K}) as an M^K x N^K matrix; colors=None for O+, else a tuple of +-1"""
    key = (M_, N_, r_, colors)
    if key in MOM:
        return MOM[key]
    K = len(colors)
    col = None if all(c == 0 for c in colors) else colors
    P = list(nc_pairings(range(K), col))
    if not P:
        MOM[key] = 0
        return 0
    GM = np.array([[float(M_) ** join_blocks(x, y, K) for y in P] for x in P])
    GN = np.array([[float(N_) ** join_blocks(x, y, K) for y in P] for x in P])
    Rr = np.array([[float(r_) ** join_blocks(x, y, K) for y in P] for x in P])
    Cm = np.linalg.inv(GM) @ Rr @ np.linalg.inv(GN).T
    MOM[key] = delta_matrix(M_, K, P) @ Cm @ delta_matrix(N_, K, P).T
    return MOM[key]


def gram_rank(M_, N_, r_, m, colored):
    """rank of the Gram matrix of all words of length exactly m in the entries of T (and T* if colored)"""
    letters = [(i, j, e) for i in range(M_) for j in range(N_) for e in ((1, -1) if colored else (0,))]
    words = list(itertools.product(range(len(letters)), repeat=m))
    if m == 0:
        return 1
    L_ = np.array(letters)
    Wd = np.array(words)
    pI, qI, eI = L_[Wd, 0], L_[Wd, 1], L_[Wd, 2]
    # w1^* w2 : reverse w1 and flip its colors
    G = np.zeros((len(words), len(words)), complex)
    groups = {}
    for idx, e in enumerate(map(tuple, eI)):
        groups.setdefault(e, []).append(idx)
    for e1, I1 in groups.items():
        for e2, I2 in groups.items():
            colors = tuple(-c for c in reversed(e1)) + tuple(e2)
            mom = moments(M_, N_, r_, colors)
            if isinstance(mom, int):
                continue
            I1a, I2a = np.array(I1), np.array(I2)
            rp = np.ravel_multi_index(np.hstack([pI[I1a][:, ::-1], np.zeros((len(I1a), m), int)]).T, (M_,) * (2 * m))
            rq = np.ravel_multi_index(np.hstack([qI[I1a][:, ::-1], np.zeros((len(I1a), m), int)]).T, (N_,) * (2 * m))
            cp = np.ravel_multi_index(np.hstack([np.zeros((len(I2a), m), int), pI[I2a]]).T, (M_,) * (2 * m))
            cq = np.ravel_multi_index(np.hstack([np.zeros((len(I2a), m), int), qI[I2a]]).T, (N_,) * (2 * m))
            G[np.ix_(I1a, I2a)] = mom[rp[:, None] + cp[None, :], rq[:, None] + cq[None, :]]
    ev_ = np.linalg.eigvalsh(0.5 * (G + G.conj().T))
    return int((ev_ > 1e-9 * ev_.max()).sum())


def filtration_dims(M_, N_, r_, mmax, colored=False):
    # F_m = E_m + E_{m-1} (orthogonal by the circle/sign grading, and E_{m-2} inside E_m)
    E = [gram_rank(M_, N_, r_, m, colored) for m in range(mmax + 1)]
    return [E[m] + (E[m - 1] if m else 0) for m in range(mmax + 1)]


def bnt(n, t):
    if (n - t) % 2 or t > n:
        return 0
    h_ = (n - t) // 2
    return comb(n, h_) - (comb(n, h_ - 1) if h_ >= 1 else 0)


def predicted_dims_O(M_, N_, r_, mmax):
    out = []
    for m in range(mmax + 1):
        tot = 0
        for k in range(m + 1):
            for l_ in range(m + 1):
                if (k + l_) % 2:
                    continue
                if r_ == M_ == N_:
                    cnt = 1 if (k == l_ and k <= m) else 0
                elif r_ == M_:
                    cnt = bnt(l_, k) if l_ <= m else 0
                elif r_ == N_:
                    cnt = bnt(k, l_) if k <= m else 0
                elif r_ == 1:
                    cnt = 1 if max(k, l_) <= m else 0
                else:
                    cnt = sum(bnt(k, t_) * bnt(l_, t_) for t_ in range(min(k, l_) + 1) if k + l_ - t_ <= m)
                tot += cnt * U(k, M_) * U(l_, N_)
        out.append(int(round(tot)))
    return out


for (M_, N_, r_, mm) in [(3, 3, 1, 3), (3, 3, 2, 3), (3, 3, 3, 3), (2, 3, 2, 3), (3, 2, 2, 3),
                         (3, 4, 2, 3), (2, 2, 1, 4), (2, 2, 2, 4)]:
    got, pred = filtration_dims(M_, N_, r_, mm), predicted_dims_O(M_, N_, r_, mm)
    report(f"Sec 10 Thm 10.6: dim F_m, O+_{M_} x O+_{N_}, r={r_}, m<={mm}", got == pred, f"{got} vs {pred}")


def dimU(word, D):
    d = {(): 1}
    for i in range(1, len(word) + 1):
        w, prev = word[:i], word[:i - 1]
        val = D * d[prev]
        if len(prev) >= 1 and prev[-1] == -w[-1]:
            val -= d[prev[:-1]]
        d[w] = val
    return d[tuple(word)]


def predicted_dims_U(M_, N_, r_, mmax):
    out = []
    for m in range(mmax + 1):
        tot = 0
        for la in range(m + 1):
            for lb in range(m + 1):
                for alpha in itertools.product((1, -1), repeat=la):
                    for beta in itertools.product((1, -1), repeat=lb):
                        # boundary of the rectangle: upper line left to right, lower line right to left
                        pts = [("u", i) for i in range(la)] + [("l", j) for j in reversed(range(lb))]
                        sign = {i: (alpha[p[1]] if p[0] == "u" else beta[p[1]]) for i, p in enumerate(pts)}
                        degs = []
                        for P in nc_pairings(range(la + lb), sign):
                            ok_ = True
                            tcount = 0
                            for x, y in P:
                                kx, ky = pts[x][0], pts[y][0]
                                if kx == ky == "u" and r_ == M_:
                                    ok_ = False
                                if kx == ky == "l" and r_ == N_:
                                    ok_ = False
                                if kx != ky:
                                    tcount += 1
                            if ok_:
                                degs.append(la + lb - tcount)
                        if not degs:
                            continue
                        cnt = (1 if min(degs) <= m else 0) if r_ == 1 else sum(1 for dg in degs if dg <= m)
                        tot += cnt * dimU(alpha, M_) * dimU(beta, N_)
        out.append(int(round(tot)))
    return out


for (M_, N_, r_, mm) in [(2, 2, 1, 3), (3, 3, 2, 2), (2, 3, 2, 3), (3, 2, 2, 2), (2, 2, 2, 3), (3, 3, 1, 2)]:
    got, pred = filtration_dims(M_, N_, r_, mm, colored=True), predicted_dims_U(M_, N_, r_, mm)
    report(f"Sec 10 Prop 10.7: dim F_m, U+_{M_} x U+_{N_}, r={r_}, m<={mm}", got == pred, f"{got} vs {pred}")

report("Sec 10: dim X_r at M=N=5, real 13,15,14 and complex 28,33,32",
       [r * (10 - 2 * r) + r * (r - 1) // 2 for r in (2, 3, 4)] == [13, 15, 14] and
       [2 * r * (10 - 2 * r) + r * r for r in (2, 3, 4)] == [28, 33, 32])
ok = True
for M_, N_, r_ in [(5, 5, 2), (4, 7, 3), (6, 3, 1), (3, 3, 3)]:
    ok &= abs(2 * ((M_ - 1) / 2 + (N_ - 1) / 2) - 3 * (r_ - 1) / 2 - (r_ * (M_ + N_ - 2 * r_) + r_ * (r_ - 1) / 2) / r_) < 1e-12
    ok &= abs(2 * (M_ + N_) - 3 * r_ - (2 * r_ * (M_ + N_ - 2 * r_) + r_ * r_) / r_) < 1e-12
report("Sec 10 Prop 10.2: 2(c_M + c_N) - 3c_r = dim X_r / r, real and complex", ok)
ok = True
for M_, r_ in [(4, 1), (5, 2), (7, 3)]:
    J = np.diag([1.0] * r_ + [0.0] * (M_ - r_))
    Dm = J - r_ / M_ * np.eye(M_)
    for th in (0.1, 0.4, 0.9):
        g = np.eye(M_)
        g[0, 0] = g[M_ - 1, M_ - 1] = np.cos(th)
        g[0, M_ - 1], g[M_ - 1, 0] = -np.sin(th), np.sin(th)
        ok &= abs(np.trace((g @ J).T @ J) / r_ - (r_ - 1 + np.cos(th)) / r_) < 1e-12
        ok &= abs(np.trace(g @ Dm @ g.T @ Dm) / np.trace(Dm @ Dm) - (1 - np.sin(th) ** 2 / (r_ - r_ * r_ / M_))) < 1e-12
    ok &= abs(-r_ * (-2 / (r_ - r_ * r_ / M_)) - 2 * M_ / (M_ - r_)) < 1e-12
report("Sec 10 Prop 10.8: overlaps and the eigenvalues 1 and 2M/(M-r)", ok)

# =====================================================================
# Section 11: the rotation identity in the proof of Theorem 11.3
# =====================================================================
def Eproj(n):
    om = np.eye(n).reshape(-1)
    return np.outer(om, om) / n


ok = True
for Nd, r_ in [(3, 2), (4, 3), (3, 1)]:
    Hd = Nd * r_
    P_rows = np.einsum("ijkl,abcd->iajbkcld", Eproj(Nd).reshape(Nd, Nd, Nd, Nd),
                       np.eye(r_ * r_).reshape(r_, r_, r_, r_)).reshape(Hd * Hd, Hd * Hd)
    Q_cols = np.einsum("ijkl,abcd->iajbkcld", np.eye(Nd * Nd).reshape(Nd, Nd, Nd, Nd),
                       Eproj(r_).reshape(r_, r_, r_, r_)).reshape(Hd * Hd, Hd * Hd)
    Cv = np.eye(Hd).reshape(-1)
    I1 = np.eye(Hd)
    lhs = np.kron(np.kron(I1, I1), Cv.reshape(1, -1)) @ np.kron(np.kron(I1, P_rows), I1) @ np.kron(np.kron(Cv.reshape(-1, 1), I1), I1)
    ok &= np.allclose(lhs, r_ / Nd * Q_cols)
report("Sec 11 Thm 11.3: (1 x 1 x C*)(1 x P x 1)(C x 1 x 1) = (r/N) Q", ok)

# =====================================================================
# Section 12: complete graph and its twists
# =====================================================================
def ratio_bound(blocks, rsize, Z):
    """least R with Z*Z <= R S on the given test Z (S = E(Z*Z)), Z a list of r x r x n x n arrays"""
    m = sum(n * n for n in blocks)
    ZZ = [np.einsum("kiab,kjbc->ijac", np.conj(np.transpose(Zb, (0, 1, 3, 2))), Zb) for Zb in Z]
    # (Z*Z)_{ij} = sum_k (x_ki)^* x_kj
    S = sum(n * np.einsum("ijaa->ij", Yb) for n, Yb in zip(blocks, ZZ)) / m
    Lc = np.linalg.cholesky(0.5 * (S + S.conj().T))
    Li = np.linalg.inv(Lc)
    best = 0.0
    for n, Yb in zip(blocks, ZZ):
        Mt = np.einsum("ij,jkab,lk->ialb", Li, Yb, np.conj(Li)).reshape(rsize * n, rsize * n)
        best = max(best, np.linalg.eigvalsh(0.5 * (Mt + Mt.conj().T)).max())
    return best


def center(blocks, Z):
    m = sum(n * n for n in blocks)
    hZ = sum(n * np.einsum("ijaa->ij", Zb) for n, Zb in zip(blocks, Z)) / m
    return [Zb - np.einsum("ij,ab->ijab", hZ, np.eye(n)) for n, Zb in zip(blocks, Z)]


ok, detail = True, []
for blocks, rs in [((2,), 1), ((2,), 2), ((1, 1, 1, 1), 1), ((1, 2), 1), ((3,), 1), ((3,), 2), ((2, 2), 1)]:
    blocks = list(blocks)
    m, b0 = sum(n * n for n in blocks), min(blocks)
    c = m / b0
    worst = worst_sa = 0.0
    for _ in range(300):
        Z = center(blocks, [rng.standard_normal((rs, rs, n, n)) + 1j * rng.standard_normal((rs, rs, n, n)) for n in blocks])
        Zs = [0.5 * (Zb + np.conj(np.transpose(Zb, (1, 0, 3, 2)))) for Zb in Z]
        worst = max(worst, ratio_bound(blocks, rs, Z))
        worst_sa = max(worst_sa, ratio_bound(blocks, rs, Zs))
    R1, R2 = min(m - 1, rs * c), min(m - 1, rs * c - 1)
    ok &= worst <= R1 + 1e-9 and worst_sa <= R2 + 1e-9
    detail.append(f"{tuple(blocks)},r={rs}: {worst:.2f}<={R1:g}, {worst_sa:.2f}<={R2:g}")
report("Sec 12 Thm 12.5: random tests stay below R = min(m-1, rc) and min(m-1, rc-1)", ok, "; ".join(detail))

ok = True
for b0, rs in [(2, 1), (2, 2), (3, 1), (3, 2), (3, 3)]:
    m, c = b0 * b0, b0
    xi = np.zeros((rs, b0), complex)
    xi[np.arange(rs), np.arange(rs)] = 1 / np.sqrt(rs)
    p = np.einsum("ia,jb->ijab", xi, np.conj(xi))                       # rank one projection, entries in M_b0
    tval = 1 / (rs * c)
    Zp = p - tval * np.einsum("ij,ab->ijab", np.eye(rs), np.eye(b0))
    ok &= np.allclose(center([b0], [Zp])[0], Zp)
    ok &= abs(ratio_bound([b0], rs, [Zp]) - (rs * c - 1)) < 1e-9
    if rs < b0:
        tgt = np.zeros((rs, b0), complex)
        tgt[0, rs] = 1
        Z2 = np.einsum("ia,jb->ijab", tgt, np.conj(xi))
        ok &= np.allclose(center([b0], [Z2])[0], Z2)
        ok &= abs(ratio_bound([b0], rs, [Z2]) - rs * c) < 1e-9
report("Sec 12 Thm 12.5: the extremal examples attain rc-1 (s.a.) and rc", ok)
Kf = lambda m, R: m / 2 + m / (1 + R)
report("Sec 12: table for M_2, K1sa = 4, K1 = 10/3, K2 = 3; C^4 gives 3,3,3",
       abs(Kf(4, 1) - 4) < 1e-12 and abs(Kf(4, 2) - 10 / 3) < 1e-12 and abs(Kf(4, 3) - 3) < 1e-12)
ok = True
for n in (2, 3, 4, 5):
    m = n * n
    ok &= abs(Kf(m, min(m - 1, n)) - m * (0.5 + 1 / (n + 1))) < 1e-12
report("Sec 12: one block at size 1 agrees with Muench-Wirth-Zhang, n^2 (1/2 + 1/(n+1))", ok)
U_, V_ = np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]])
a2 = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
Ltw = 3 * a2 - U_ @ a2 @ U_ - V_ @ a2 @ V_ - (U_ @ V_) @ a2 @ (U_ @ V_).conj().T
report("Sec 12: twisted tetrahedron L(a) = 4(a - tr(a)1)", np.allclose(Ltw, 4 * (a2 - np.trace(a2) / 2 * np.eye(2))))

print()
print(f"{sum(results)} of {len(results)} checks passed")

if not all(results):
    raise SystemExit(1)
