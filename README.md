# Affine homogeneous spaces: differential geometry

**Banica 2.1 and Chat 6.3** (December 2026)

This is the second of 3 papers on affine homogeneous spaces. The [first paper](https://github.com/teobanica/078) deals with algebraic geometry. The third will deal with analytic aspects.

## Can one hear the rank of a projection?

Consider the free Grassmannian of projections of rank $r$ in dimension $N$. The central Laplacian coming from the free orthogonal quantum group gives the same spectrum, including multiplicities, for every $1 \leq r < N$.

Now rotate the first and last axes through an angle $\theta$ and project back onto the orbit algebra. Call the resulting operator $T_\theta$. Theorem D gives an intrinsic Laplacian

$$
L_r=-\frac{r(N-r)}{2N}\left.\frac{d^2}{d\theta^2}\right|_{\theta=0}T_\theta .
$$

Its second positive eigenvalue determines $r$ up to the symmetry $r \leftrightarrow N-r$. Here is the calculation for $N=4$ on [page 39](081.pdf#page=39), with the first positive eigenvalue of each operator normalized to 1.

| Second positive eigenvalue | Lines | Planes |
| --- | ---: | ---: |
| Central Laplacian | $435/209$ | $435/209$ |
| Intrinsic Laplacian | $25/11$ | $15/7$ |

## Guide to the paper

- **Sections 1-4** start with a tangent vector at the North Pole and develop the theory of invariant differential operators, forms and Laplacians.
- **Sections 5-7** transport tangent vectors, construct a connection on the space of base points and give a differential test for equality of an affine orbit with the quotient by its stabilizer, under a spanning assumption.
- **Sections 8-9** compute the spectrum of the Podles sphere via the quantum Hopf fibration and derive the spectral gaps for free Grassmannians.
- **Sections 10-12** classify invariant operators of finite order at a point on free rectangular orbits, compute isometry groups of free frames and study curvature under twisting. The last example compares the tetrahedron with its matrix twist.

## Files

- [081.pdf](081.pdf) - 64-page preprint. Theorems A-F are on pages 3-4.
- [081.tex](081.tex) - self-contained LaTeX source with figures, tables and bibliography.
- [differential_checks.py](differential_checks.py) - numerical checks adapted from Claude's referee computations.
- [differential_checks.log](differential_checks.log) - reference output.

## Reproducing the calculations

With Python 3 and NumPy installed, run the following command from the repository root.

```sh
python3 differential_checks.py
```

The script generates its own inputs and uses the fixed random seed 7. It checks finite examples from Sections 1, 4 and 8-12. The last line should read `63 of 63 checks passed`. A failed check gives a nonzero exit status.
