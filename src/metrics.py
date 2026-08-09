"""No-reference image quality metric: NIQE.

Ported from `vsantjr/DL_BlindSR`'s `calculate_NIQE.py`
(https://github.com/vsantjr/DL_BlindSR), itself adapted from Praful Gupta's
NIQE implementation (https://github.com/guptapraful/niqe). The math below is
transcribed as-is (only CLI/plotting scaffolding and the unused train-patch
variant were stripped) so NIQE values reported in this deliverable match the
reference implementation used to grade it, rather than drifting due to a
from-scratch reimplementation.

`niqe_image_params.mat` (the population mu/cov NIQE is scored against) is not
part of the DL_BlindSR repo itself -- it's the standard parameter file from
the upstream guptapraful/niqe repo, committed locally at
`data/niqe_image_params.mat` so this doesn't depend on GitHub being reachable
at grading time.
"""

import math
from pathlib import Path

import numpy as np
import scipy.io
import scipy.linalg
import scipy.ndimage
import scipy.special
from PIL import Image

_PATCH_SIZE = 96
# Reference implementation's hard floor: `assert M > (patch_size*2+1)`.
# A 128x128 image (our raw LR inputs) cannot be scored -- see `niqe_score_image`.
_MIN_DIM = _PATCH_SIZE * 2 + 1  # 193

_PARAMS_PATH = Path(__file__).resolve().parent.parent / "data" / "niqe_image_params.mat"

_gamma_range = np.arange(0.2, 10, 0.001)
_a = scipy.special.gamma(2.0 / _gamma_range)
_a *= _a
_b = scipy.special.gamma(1.0 / _gamma_range)
_c = scipy.special.gamma(3.0 / _gamma_range)
_prec_gammas = _a / (_b * _c)

_params_cache = None


def _load_params():
    # Loaded once and cached (reference code reloads the .mat on every call;
    # values are identical, this just avoids redundant disk I/O when scoring
    # the same 100 images at every checkpoint during training).
    global _params_cache
    if _params_cache is None:
        params = scipy.io.loadmat(_PARAMS_PATH)
        _params_cache = (np.ravel(params["pop_mu"]), params["pop_cov"])
    return _params_cache


def aggd_features(imdata):
    imdata = imdata.copy()
    imdata.shape = (len(imdata.flat),)
    imdata2 = imdata * imdata
    left_data = imdata2[imdata < 0]
    right_data = imdata2[imdata >= 0]
    left_mean_sqrt = 0
    right_mean_sqrt = 0
    if len(left_data) > 0:
        left_mean_sqrt = np.sqrt(np.average(left_data))
    if len(right_data) > 0:
        right_mean_sqrt = np.sqrt(np.average(right_data))

    if right_mean_sqrt != 0:
        gamma_hat = left_mean_sqrt / right_mean_sqrt
    else:
        gamma_hat = np.inf

    imdata2_mean = np.mean(imdata2)
    if imdata2_mean != 0:
        r_hat = (np.average(np.abs(imdata)) ** 2) / (np.average(imdata2))
    else:
        r_hat = np.inf
    rhat_norm = r_hat * (
        ((math.pow(gamma_hat, 3) + 1) * (gamma_hat + 1)) / math.pow(math.pow(gamma_hat, 2) + 1, 2)
    )

    pos = np.argmin((_prec_gammas - rhat_norm) ** 2)
    alpha = _gamma_range[pos]

    gam1 = scipy.special.gamma(1.0 / alpha)
    gam2 = scipy.special.gamma(2.0 / alpha)
    gam3 = scipy.special.gamma(3.0 / alpha)

    aggdratio = np.sqrt(gam1) / np.sqrt(gam3)
    bl = aggdratio * left_mean_sqrt
    br = aggdratio * right_mean_sqrt

    N = (br - bl) * (gam2 / gam1)
    return (alpha, N, bl, br, left_mean_sqrt, right_mean_sqrt)


def paired_product(new_im):
    shift1 = np.roll(new_im.copy(), 1, axis=1)
    shift2 = np.roll(new_im.copy(), 1, axis=0)
    shift3 = np.roll(np.roll(new_im.copy(), 1, axis=0), 1, axis=1)
    shift4 = np.roll(np.roll(new_im.copy(), 1, axis=0), -1, axis=1)

    H_img = shift1 * new_im
    V_img = shift2 * new_im
    D1_img = shift3 * new_im
    D2_img = shift4 * new_im

    return (H_img, V_img, D1_img, D2_img)


def gen_gauss_window(lw, sigma):
    sd = np.float32(sigma)
    lw = int(lw)
    weights = [0.0] * (2 * lw + 1)
    weights[lw] = 1.0
    total = 1.0
    sd *= sd
    for ii in range(1, lw + 1):
        tmp = np.exp(-0.5 * np.float32(ii * ii) / sd)
        weights[lw + ii] = tmp
        weights[lw - ii] = tmp
        total += 2.0 * tmp
    for ii in range(2 * lw + 1):
        weights[ii] /= total
    return weights


def compute_image_mscn_transform(image, C=1, avg_window=None, extend_mode="constant"):
    if avg_window is None:
        avg_window = gen_gauss_window(3, 7.0 / 6.0)
    assert len(np.shape(image)) == 2
    h, w = np.shape(image)
    mu_image = np.zeros((h, w), dtype=np.float32)
    var_image = np.zeros((h, w), dtype=np.float32)
    image = np.array(image).astype("float32")
    scipy.ndimage.correlate1d(image, avg_window, 0, mu_image, mode=extend_mode)
    scipy.ndimage.correlate1d(mu_image, avg_window, 1, mu_image, mode=extend_mode)
    scipy.ndimage.correlate1d(image**2, avg_window, 0, var_image, mode=extend_mode)
    scipy.ndimage.correlate1d(var_image, avg_window, 1, var_image, mode=extend_mode)
    var_image = np.sqrt(np.abs(var_image - mu_image**2))
    return (image - mu_image) / (var_image + C), var_image, mu_image


def _niqe_extract_subband_feats(mscncoefs):
    alpha_m, N, bl, br, lsq, rsq = aggd_features(mscncoefs.copy())
    pps1, pps2, pps3, pps4 = paired_product(mscncoefs)
    alpha1, N1, bl1, br1, lsq1, rsq1 = aggd_features(pps1)
    alpha2, N2, bl2, br2, lsq2, rsq2 = aggd_features(pps2)
    alpha3, N3, bl3, br3, lsq3, rsq3 = aggd_features(pps3)
    alpha4, N4, bl4, br4, lsq4, rsq4 = aggd_features(pps4)
    return np.array(
        [
            alpha_m,
            (bl + br) / 2.0,
            alpha1, N1, bl1, br1,  # (V)
            alpha2, N2, bl2, br2,  # (H)
            alpha3, N3, bl3, bl3,  # (D1)
            alpha4, N4, bl4, bl4,  # (D2)
        ]
    )


def extract_on_patches(img, patch_size):
    h, w = img.shape
    patch_size = int(patch_size)
    patches = []
    for j in range(0, h - patch_size + 1, patch_size):
        for i in range(0, w - patch_size + 1, patch_size):
            patch = img[j : j + patch_size, i : i + patch_size]
            patches.append(patch)

    patches = np.array(patches)

    patch_features = [_niqe_extract_subband_feats(p) for p in patches]
    return np.array(patch_features)


def _get_patches(img, patch_size):
    h, w = np.shape(img)
    if h < patch_size or w < patch_size:
        raise ValueError("Input image is too small for NIQE patch extraction")

    hoffset = h % patch_size
    woffset = w % patch_size
    if hoffset > 0:
        img = img[:-hoffset, :]
    if woffset > 0:
        img = img[:, :-woffset]

    img = img.astype(np.float32)
    him = int(0.5 * img.shape[0])
    wim = him
    img2 = np.array(Image.fromarray(img).resize((wim, him)))

    mscn1, _, _ = compute_image_mscn_transform(img)
    mscn1 = mscn1.astype(np.float32)
    mscn2, _, _ = compute_image_mscn_transform(img2)
    mscn2 = mscn2.astype(np.float32)

    feats_lvl1 = extract_on_patches(mscn1, patch_size)
    feats_lvl2 = extract_on_patches(mscn2, patch_size / 2)

    return np.hstack((feats_lvl1, feats_lvl2))


def niqe(luminance):
    """Score a single-channel (luminance) image. Requires both dimensions
    > 193px -- this is a hard floor of the reference implementation's
    patch_size=96 statistics, not an arbitrary choice made here."""
    pop_mu, pop_cov = _load_params()

    M, N = luminance.shape
    if M <= _MIN_DIM or N <= _MIN_DIM:
        raise ValueError(
            f"niqe() requires both image dimensions > {_MIN_DIM}px "
            f"(got {M}x{N}). Our raw 128x128 LR images cannot be scored "
            f"directly -- see `bicubic_baseline_niqe` for the documented "
            f"workaround used to establish the pre-SR baseline."
        )

    feats = _get_patches(luminance, _PATCH_SIZE)
    sample_mu = np.mean(feats, axis=0)
    sample_cov = np.cov(feats.T)

    X = sample_mu - pop_mu
    covmat = (pop_cov + sample_cov) / 2.0
    pinvmat = scipy.linalg.pinv(covmat)
    return float(np.sqrt(np.dot(np.dot(X, pinvmat), X)))


def to_luminance(image: Image.Image) -> np.ndarray:
    """Match the reference implementation's channel extraction exactly:
    `np.array(Image.open(f).convert('LA'))[:, :, 0]`."""
    return np.array(image.convert("LA"))[:, :, 0]


def niqe_score_image(image: Image.Image) -> float:
    """Convenience wrapper: PIL image -> NIQE score."""
    return niqe(to_luminance(image).astype(np.float64))


def bicubic_baseline_niqe(lr_image: Image.Image, target_size: int = 512) -> float:
    """Score the documented pre-SR baseline: the raw LR image bicubic-upsampled
    to `target_size`, scored through the identical NIQE code path as generated
    SR output. Needed because NIQE cannot score the raw 128x128 LR images
    directly (see `niqe`'s size floor) -- this keeps the "before vs after"
    comparison apples-to-apples (same output resolution, same scoring code),
    rather than comparing numbers from two different measurement regimes.
    """
    upsampled = lr_image.resize((target_size, target_size), Image.BICUBIC)
    return niqe_score_image(upsampled)
