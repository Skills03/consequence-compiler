# Geometric Action-Karma

## Four Axioms

1. **Covariance:** changing internal coordinates cannot change meaning.
2. **Locality:** an infinitesimal action changes only the present state.
3. **Composition:** consecutive actions compose associatively.
4. **Karma:** action order persists exactly when its future consequences differ.

Let geometric state `z(x)` live in a vector fiber over causal state `x`. Local
coordinates are arbitrary frames `R(x)`.

## Connection Is Forced

Every smooth local linear transport has the infinitesimal form

```text
U(x + dx, x) = I - A_mu(x) dx^mu + O(|dx|^2).
```

Covariance `z' = Rz` forces

```text
A'_mu = R A_mu R^-1 - (partial_mu R) R^-1.
```

This transformation law defines a connection. Along an action path `gamma`,
locality and composition give

```text
D_t z = dz/dt + A_mu(x) dx^mu/dt z = 0,

U_gamma = P exp(-integral_gamma A),

U_(gamma_2 o gamma_1) = U_(gamma_2) U_(gamma_1).
```

**Representation theorem:** every smooth local linear path rule satisfying
identity, reparameterization invariance, and composition determines one such
connection by its first-order term. Conversely, every connection defines that
path rule by the path-ordered exponential. Therefore the four axioms select
geometric transport, not attention.

## Karma Is Transport; Irreducible Karma Is Curvature

The irreducible order interaction is

```text
F_mu_nu = partial_mu A_nu - partial_nu A_mu + [A_mu, A_nu].
```

For an infinitesimal action loop enclosing oriented area `dS`,

```text
U_loop = I - F_mu_nu dS^mu_nu + higher order.
```

Parallel transport is the complete propagated action effect. Flat geometry can
still contain consequential displacement. Curvature measures the additional
order-dependent part: `F = 0` is locally path-independent, while nonzero
curvature leaves holonomy after a loop. That residue is history that cannot be
removed without changing future consequences.

For a perturbation `delta A_t` at time `t`, its complete final effect is

```text
delta U(T,0)
  = - integral U(T,t) delta A_t U(t,0) dt,

delta z_T = -U(T,t) delta A_t z_t dt.
```

The left factor transports an action through everything that happens later;
the right factor supplies the state created by everything earlier. This is the
exact geometric credit and consequence law. No next-token or next-action
objective appears.

## Minimal Replacement

In an orthonormal frame, metric compatibility makes `A` skew-symmetric. For a
locally constant action edge, one step is

```text
edge_t = exp(-A(x_t, a_t))
z_(t+1) = edge_t z_t
U_(t+1) = edge_t U_t.
```

Observations are coordinate-invariant measurements of the transported state.
The current geometric state and transport replace the transcript:

```text
tokens + all-pairs attention
    -> local connection + parallel transport + curvature/holonomy.
```

For fiber dimension `d`, retained transport memory is `O(d^2)` and path work is
`O(T C(d))`, where `C(d)` is one geometric update. Standard full attention uses
`O(Tw)` retained context and `O(T^2 w)` work. Geometry wins whenever its
intrinsic dimension and update cost grow slower than context.

This is the mathematical core. Coordinates, matrices, and implementations are
charts for it; they are not the ontology. No loss function or training claim is
part of the derivation.
