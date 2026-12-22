"""GAE and GAE+ decoder fitting, adapted from MLAI-Yonsei/GAE."""

import torch

from .settings import Recipe


def shrink_covariance(centered, weight, reference=None):
    """Shrink the empirical covariance toward the decoder or centered ID targets."""
    x = centered.double()
    n = len(x)
    sample = x.T @ x / n
    if reference is None:
        gram = weight.double() @ weight.double().T
        target = gram * ((sample * gram).sum() / gram.square().sum())
    else:
        ref = reference.to(device=x.device, dtype=torch.float64)
        ref = ref - ref.mean(0, keepdim=True)
        target = ref.T @ ref / len(ref)
    noise = (x.square().sum(1).square().sum() / n - sample.square().sum()) / n
    distance = (sample - target).square().sum()
    rho = float((noise / distance).clamp(0, 1)) if distance > 0 else 0.0
    return ((1 - rho) * sample + rho * target).to(centered.dtype), rho


def align(weight, targets, rank, shrink, reference, llama):
    """Compute a Procrustes alignment and restore each decoder column norm."""
    x = targets - targets.mean(0, keepdim=True)
    if shrink:
        cov, _ = shrink_covariance(x, weight, reference)
    else:
        cov = x.T @ x / (len(x) - 1)
    values, basis = torch.linalg.eigh(cov)
    if llama:
        # Table 3 works with a 4096 x 131072 decoder. Use its smaller Gram matrix.
        source = torch.linalg.eigh(weight @ weight.T)[1][:, -rank:]
        dest = basis[:, -rank:]
        left, _, right = torch.linalg.svd(dest.T @ source)
        aligned = (dest @ left @ right) @ (source.T @ weight)
    else:
        source = torch.linalg.svd(weight, full_matrices=False)[0][:, :rank]
        dest = basis[:, torch.argsort(values, descending=True)[:rank]]
        left, _, right = torch.linalg.svd(dest.T @ source, full_matrices=False)
        aligned = dest @ (left @ right) @ (source.T @ weight)
    return aligned * (weight.norm(dim=0) / (aligned.norm(dim=0) + 1e-8)), dest


def refit(codes, targets, aligned, basis, recipe, fixed_bias=None):
    """Solve the affine ridge problem in the aligned subspace and its complement."""
    if fixed_bias is None:
        z_mean, y_mean = codes.mean(0), targets.mean(0)
        z = codes - z_mean
    else:
        z_mean, y_mean = torch.zeros_like(codes[0]), fixed_bias
        z = codes
    q = torch.linalg.qr(basis, mode="complete")[0]
    rank = basis.shape[1]
    y = (targets - y_mean) @ q
    # Retain the arithmetic of the reference prior with lambda_ID = 0.
    prior = q.T @ ((recipe.lam_pres * aligned) / recipe.lam_pres)
    gram = z @ z.T
    gram = 0.5 * (gram + gram.T)
    eye = torch.eye(len(z), device=z.device, dtype=z.dtype)

    def solve(part, penalty):
        if not y[:, part].shape[1]:
            return prior[part]
        residual = y[:, part] - z @ prior[part].T
        dual = torch.linalg.solve(gram + max(penalty, 1e-6) * eye, residual)
        return prior[part] + dual.T @ z

    inside = solve(slice(None, rank), recipe.lam_pres)
    outside = solve(slice(rank, None), recipe.lam_pres + recipe.lam_geom)
    decoder = q @ torch.cat((inside, outside), dim=0)
    return decoder, y_mean - decoder @ z_mean


def medical_gae(weight, targets, codes, recipe, alpha):
    """Table 2b GAE uses an uncentered moment and mean-loss regularization."""
    w, y, z = weight.double(), targets.double(), codes.double()
    n, rank = len(y), recipe.rank
    u = torch.linalg.eigh(y.T @ y / n)[1][:, -rank:].flip(1)
    v = torch.linalg.eigh(w @ w.T)[1].flip(1)[:, :rank]
    left, _, right = torch.linalg.svd((v.T @ w) @ (w.T @ u), full_matrices=False)
    first = u @ (right.T @ left.T) @ (v.T @ w)
    ym, zm = y.mean(0), z.mean(0)
    decoder = first
    if alpha != 1:
        p, g = recipe.lam_pres, recipe.lam_geom
        yc, zc = y - ym, z - zm
        gram = zc @ zc.T / n
        eye = torch.eye(n, dtype=y.dtype, device=y.device)

        def solve(ridge, target):
            return torch.cholesky_solve(target, torch.linalg.cholesky(gram + ridge * eye))

        pin, hin = u.T @ first, yc @ u
        inside = pin + solve(p, hin - zc @ pin.T).T @ zc / n
        prior = (first - u @ pin) * (p / (p + g))
        residual = yc - hin @ u.T - zc @ prior.T
        outside = prior + solve(p + g, residual).T @ zc / n
        decoder = (1 - alpha) * (u @ inside + outside) + alpha * first
    return decoder.to(weight.dtype), (ym - decoder @ zm).to(weight.dtype)


@torch.no_grad()
def adapt(
    weight,
    bias,
    codes,
    targets,
    recipe: Recipe,
    *,
    method="GAE+",
    profile="general",
    id_targets=None,
):
    """Fit a [d, k] decoder and [d] bias from [n, k] codes and [n, d] targets."""
    if method not in ("GAE", "GAE+") or profile not in ("general", "medical", "llama"):
        raise ValueError("Unknown method or benchmark profile")
    d, k = weight.shape
    n = len(targets)
    if (
        n < 2
        or targets.shape != (n, d)
        or codes.shape != (n, k)
        or bias.shape != (d,)
        or recipe.rank > min(d, k)
    ):
        raise ValueError("Incompatible adaptation shapes or rank")
    plus = method == "GAE+"
    reference = None
    if plus and recipe.shrink == "id":
        if (
            id_targets is None
            or id_targets.ndim != 2
            or id_targets.shape[1] != d
            or len(id_targets) < 2
        ):
            raise ValueError("ID shrinkage needs reference targets of shape [n_id, d]")
        reference = id_targets
    a, b = recipe.eta
    alpha = a / (a + b)
    if not plus and profile == "medical":
        return medical_gae(weight, targets, codes, recipe, alpha)
    # Without shrinkage the centered sample covariance has rank at most n - 1.
    rank = recipe.rank if plus else min(recipe.rank, n - 1)
    first, basis = align(weight, targets, rank, plus, reference, profile == "llama")
    if b == 0:
        second, offset = weight, bias
    else:
        fixed = bias if plus and recipe.bias == "fixed" else None
        second, offset = refit(codes, targets, first, basis, recipe, fixed)
    if not plus and profile == "general":
        if alpha == 1:
            return first, bias
        return (1 - alpha) * second + alpha * first, offset
    return (
        (1 - a - b) * weight + a * first + b * second,
        (1 - a - b) * bias + a * bias + b * offset,
    )
