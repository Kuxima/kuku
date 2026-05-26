import pywt
import torch
import torch.nn as nn


class WaveletDecomposition(nn.Module):
    """Discrete Wavelet Transform decomposition for ECG signals.

    Decomposes each lead of the ECG signal into frequency sub-bands
    that correspond to clinically meaningful ECG components:
        Band1 (High): D1+D2 -> ~12-50 Hz  -> QRS complex morphology
        Band2 (Mid):  D3    -> ~5-12 Hz   -> P wave, ST segment
        Band3 (Low):  D4+A4 -> ~0-5 Hz    -> T wave, cardiac rhythm
    """

    def __init__(self, wavelet='db6', level=4, signal_length=1000):
        super().__init__()
        self.wavelet = wavelet
        self.level = level
        self.signal_length = signal_length

        # Precompute wavelet filters for GPU computation
        w = pywt.Wavelet(wavelet)
        self.register_buffer('dec_lo', torch.tensor(w.dec_lo, dtype=torch.float32))
        self.register_buffer('dec_hi', torch.tensor(w.dec_hi, dtype=torch.float32))
        self.register_buffer('rec_lo', torch.tensor(w.rec_lo, dtype=torch.float32))
        self.register_buffer('rec_hi', torch.tensor(w.rec_hi, dtype=torch.float32))

    def dwt1d(self, x):
        """Single-level 1D DWT using conv1d.

        Args:
            x: (B, C, L)
        Returns:
            approx: (B, C, L/2), detail: (B, C, L/2)
        """
        B, C, L = x.shape
        filt_len = self.dec_lo.shape[0]

        # Pad to maintain length
        pad = filt_len - 1
        x_pad = torch.nn.functional.pad(x, (pad, 0), mode='constant')

        # Low-pass (approximation) and high-pass (detail) filters
        lo = self.dec_lo.unsqueeze(0).unsqueeze(0).expand(C, 1, -1)
        hi = self.dec_hi.unsqueeze(0).unsqueeze(0).expand(C, 1, -1)

        approx = torch.nn.functional.conv1d(x_pad, lo, stride=2, groups=C)
        detail = torch.nn.functional.conv1d(x_pad, hi, stride=2, groups=C)
        return approx, detail

    def forward(self, x):
        """Multi-level DWT decomposition.

        Args:
            x: (B, 12, 1000) raw 12-lead ECG
        Returns:
            bands: dict with keys 'band1', 'band2', 'band3'
                   each value is (B, 12, L_i) reconstructed sub-band signal
        """
        # Perform multi-level decomposition
        coeffs = []
        current = x
        for _ in range(self.level):
            approx, detail = self.dwt1d(current)
            coeffs.append(detail)
            current = approx
        coeffs.append(current)  # final approximation

        # coeffs = [D1, D2, D3, D4, A4] (level=4)
        # Reconstruct 3 frequency bands by inverse DWT per band
        # Band1: D1+D2 (QRS complex, 12-50Hz)
        # Band2: D3 (P wave/ST segment, 5-12Hz)
        # Band3: D4+A4 (T wave/rhythm, 0-5Hz)

        band1 = self._reconstruct_band(coeffs, [1, 2], x.shape[-1])   # D1+D2
        band2 = self._reconstruct_band(coeffs, [3], x.shape[-1])      # D3
        band3 = self._reconstruct_band(coeffs, [4], x.shape[-1])      # D4+A4

        return {'band1': band1, 'band2': band2, 'band3': band3}

    def _reconstruct_band(self, coeffs, detail_levels, target_length):
        """Reconstruct a sub-band signal from selected detail coefficients.

        Sets non-selected coefficients to zero and performs full IDWT.
        Uses numpy/scipy for reconstruction (called only during preprocessing
        or with torch tensors converted temporarily).
        """
        B, C = coeffs[0].shape[:2]

        # Build coefficient list for pywt: [cA_n, cD_n, cD_n-1, ..., cD_1]
        # For level=4: [cA4, cD4, cD3, cD2, cD1]
        # coeffs stored as: [cD1, cD2, cD3, cD4, cA4]

        # Create zero masks for non-selected levels
        full_coeffs = [coeffs[4]]  # cA4
        for i in [4, 3, 2, 1]:  # cD4, cD3, cD2, cD1
            idx = 4 - i  # index in our coeffs list
            if i in detail_levels:
                full_coeffs.append(coeffs[idx])
            else:
                full_coeffs.append(torch.zeros_like(coeffs[idx]))

        # Reconstruct using iterative up-sampling
        # Start from the deepest level
        current = full_coeffs[0]  # cA4 or zeros
        for i in range(len(full_coeffs) - 1, 0, -1):
            detail = full_coeffs[i]
            current = self._idwt1d(current, detail)

        # Trim or pad to target length
        if current.shape[-1] > target_length:
            current = current[..., :target_length]
        elif current.shape[-1] < target_length:
            current = torch.nn.functional.pad(
                current, (0, target_length - current.shape[-1])
            )

        return current

    def _idwt1d(self, approx, detail):
        """Single-level inverse 1D DWT."""
        B, C, L = approx.shape

        # Upsample by inserting zeros
        approx_up = torch.zeros(B, C, L * 2, device=approx.device)
        detail_up = torch.zeros(B, C, L * 2, device=detail.device)
        approx_up[:, :, 0::2] = approx
        detail_up[:, :, 0::2] = detail

        # Convolve with reconstruction filters
        filt_len = self.rec_lo.shape[0]
        lo = self.rec_lo.unsqueeze(0).unsqueeze(0).expand(C, 1, -1)
        hi = self.rec_hi.unsqueeze(0).unsqueeze(0).expand(C, 1, -1)

        pad = filt_len - 1
        approx_up = torch.nn.functional.pad(approx_up, (pad, 0))
        detail_up = torch.nn.functional.pad(detail_up, (pad, 0))

        out_lo = torch.nn.functional.conv1d(approx_up, lo, groups=C)
        out_hi = torch.nn.functional.conv1d(detail_up, hi, groups=C)

        return out_lo + out_hi


class PrecomputedWavelet(nn.Module):
    """Precomputed wavelet decomposition as input channels.

    Instead of computing DWT on-the-fly (slow on GPU), precompute
    the wavelet sub-bands and stack them as additional input channels.
    Input: (B, 12, 1000) -> Output: (B, 12*3, 1000) or dict of bands.
    """

    def __init__(self, wavelet='db6', level=4):
        super().__init__()
        self.wavelet = wavelet
        self.level = level

    @torch.no_grad()
    def decompose(self, x):
        """Decompose batch of ECG signals into 3 frequency bands.

        Args:
            x: (B, 12, L) numpy array or torch tensor
        Returns:
            bands: dict of {band_name: tensor}
        """
        import numpy as np
        if isinstance(x, torch.Tensor):
            x_np = x.cpu().numpy()
        else:
            x_np = x

        B, C, L = x_np.shape
        bands = {
            'band1': np.zeros((B, C, L), dtype=np.float32),
            'band2': np.zeros((B, C, L), dtype=np.float32),
            'band3': np.zeros((B, C, L), dtype=np.float32),
        }

        for b in range(B):
            for c in range(C):
                signal = x_np[b, c]
                coeffs = pywt.wavedec(signal, self.wavelet, level=self.level)
                # coeffs = [cA4, cD4, cD3, cD2, cD1]

                # Band1: D1+D2 (QRS)
                coeffs_b1 = [np.zeros_like(c) for c in coeffs]
                coeffs_b1[-1] = coeffs[-1]  # cD1
                coeffs_b1[-2] = coeffs[-2]  # cD2
                bands['band1'][b, c] = pywt.waverec(coeffs_b1, self.wavelet)[:L]

                # Band2: D3 (P wave/ST)
                coeffs_b2 = [np.zeros_like(c) for c in coeffs]
                coeffs_b2[-3] = coeffs[-3]  # cD3
                bands['band2'][b, c] = pywt.waverec(coeffs_b2, self.wavelet)[:L]

                # Band3: D4+A4 (T wave/rhythm)
                coeffs_b3 = [np.zeros_like(c) for c in coeffs]
                coeffs_b3[0] = coeffs[0]   # cA4
                coeffs_b3[1] = coeffs[1]   # cD4
                bands['band3'][b, c] = pywt.waverec(coeffs_b3, self.wavelet)[:L]

        return {
            k: torch.from_numpy(v) if isinstance(x, torch.Tensor) else v
            for k, v in bands.items()
        }
