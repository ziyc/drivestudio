# Stage 22 ablations: what improves the ENet edit, on front views and on shifted views

Source: `~/aris_experiments/gsrepair/results/stage22/summary_all.json` (pipeline finished 2026-12-09 22:21). All 24 arms were trained to step 2000 and locked (`weights.lock.json`, protocol `c3734105abff…`) **before** the 8 test scenes were opened, so the test numbers are a clean held-out check.

## Where each score is measured

ENet edits the Gaussians of a finished reconstruction. We then render the edited scene from two kinds of camera position and compare with the unedited scene:

| Score | Camera position | Which frames | Compared with | Pixels counted | Did ENet see these targets while editing? |
|---|---|---|---|---|---|
| **Front PSNR**, **Front LPIPS** | the real front camera, where the car actually drove (0 m) | 10 held-out frames: 5, 15, ..., 95 | the **real recorded photos** | all except people (human masks); sky and vehicles included | **No**: these photos were withheld from the reconstruction and from ENet |
| **Shifted LPIPS** (new moments; the main shifted score) | the front camera moved **3 m left and 3 m right** (a lane change the car never made) | 8 moments: 12, 24, ..., 96, both sides = 16 views | **Run 2's repaired image** at the same pose (no real photo exists there) | all pixels | **No**: no edit input ever came from these moments |
| **Shifted LPIPS (edit moments)** (extra, section 1 only) | same ±3 m shifts | 8 moments: 6, 18, ..., 90, both sides = 16 views | Run 2's repaired image | all pixels | **Yes**: ENet's input gradients are computed from Run 2's images at exactly these views |

What this means for reading the results:

- **Front** scores answer: *does the edit keep (or improve) what the real camera saw?* It is measured against real photos, so it is the most trustworthy number, but the unedited scene is already good there, so there is little room to gain.
- **Shifted** scores answer: *does the edit repair the views the car never drove through?* That is ENet's real job. There is no ground truth, so it is measured against Run 2, which ENet is trained to imitate; read it as "agreement with the teacher", and it **favours our pipeline** over methods with a different teacher.
- Every number below is a **difference, signed so that + is better**. For LPIPS (lower is better) + means LPIPS went **down**.
- **Val** = 6 scenes (016 258 325 485 724 775); **Test** = 8 sealed scenes (007 103 145 267 416 432 567 749). **± value** = standard error across scenes.

## Arm codes

Arm name = `<architecture><features>_<edits>`, e.g. `pB_12`.

| Part | Code | Meaning |
|---|---|---|
| Architecture | `p` | plain U-Net, hidden width 64 (~0.13M parameters) |
| | `s` | sparse U-Net (SpUNet, ~6.7M parameters) |
| Features | `A` | gradients only (no extra inputs) |
| | `I` | + image features (VGG) |
| | `C` | + camera / pose features |
| | `B` | + image **and** camera features |
| Edits | `1`, `3`, `12` | number of shared-weight rollout edits applied to the scene |

## Bottom line (sealed test, 8 scenes)

1. **ENet clearly improves the shifted views and slightly improves the front views.** All 24 arms have a positive average gain on all three scores on both val and test. Best arm **pB_12**:
   - **Front views (real photos, 0 m):** LPIPS 0.2568 → 0.2459 (4.2%), better on 8/8 scenes. PSNR averages +0.174 dB, **but that average is carried by one scene**: 416 (a badly reconstructed scene, 21.41 → 23.09 dB, +1.683). On the other 7 test scenes front PSNR changes by -0.14 to +0.07 dB (mean -0.042), i.e. essentially unchanged. On val, front PSNR rises on 5/6 scenes (median +0.16 dB). So on front views ENet mostly preserves the scene, with a small perceptual (LPIPS) gain and at most a small PSNR gain.
   - **Shifted views (±3 m, new moments):** LPIPS 0.3043 → 0.2826 (7.1%), better on 8/8 scenes. At the moments ENet edits from, the shifted gain is +0.0282, so most of the shifted gain carries over to moments ENet never saw. **This is where ENet's improvement is.**
2. **More edits is the biggest lever, and it works on the shifted views.** Shifted LPIPS +0.0046 ± 0.0008 per step up (helped in 188/192 comparisons); front LPIPS also improves (+0.0020 ± 0.0006); front PSNR does **not** reliably change (+0.007 ± 0.062 dB). With pB, 3 edits gives 87% of the 12-edit shifted gain at about a fifth of the time; 1 edit gives 63% in under a second.
3. **Image + camera features help the shifted views a little but reliably.** B vs A: shifted LPIPS +0.0022 ± 0.0004 (helped in 47/48 comparisons). On front views the change is within noise (PSNR +0.054 ± 0.071 dB).
4. **Image vs camera features:** image features give slightly better **front PSNR** (+0.034 ± 0.006 dB), while the **shifted** score is a tie (-0.0001).
5. **The big sparse network does not help, on either view type.** Sparse minus plain: shifted LPIPS -0.0006 ± 0.0001 (sparse won only 24/96), front PSNR -0.019 dB. The plain U-Net (~50x fewer parameters) is as good or better.
6. **Caveat for all front-PSNR averages on test:** scene 416 moves every arm's test front PSNR a lot, so use the "median scene" column in section 1 for front PSNR. Front LPIPS and shifted LPIPS do not have this problem (they improve on almost every scene).
7. **Realism of shifted views (FID vs real photos, section 6):** val, 6 scenes: ENet closes 27%–49% of the unedited (65.1) → Difix3D (45.8) gap, best pB_12 at 55.5; test, 8 sealed scenes: ENet closes 25%–49% of the unedited (73.7) → Difix3D (58.1) gap, best pB_12 at 66.1. ENet edits in seconds to ~2.5 min per scene; Difix3D takes ~28 min.
8. **Difix3D vs ENet on the 8 sealed test scenes** (added after the weight lock, section 5): front PSNR Difix3D +0.408 dB (median +0.439) vs ENet pB_12 +0.174 (median -0.018); front LPIPS +0.0168 vs +0.0109.

## 1. Every arm vs the unedited scene

Sorted by test shifted LPIPS. Raw unedited scores, val / test: front PSNR 27.954 / 28.152 dB, front LPIPS 0.1997 / 0.2568, shifted LPIPS (new moments) 0.2695 / 0.3043, shifted LPIPS (edit moments) 0.2696 / 0.3073.

**Test** (8 scenes)

| Arm | Front ΔPSNR (dB), mean | Front ΔPSNR (dB), median scene | Front ΔLPIPS | Shifted ΔLPIPS, new moments | Shifted ΔLPIPS, edit moments | Edit time (s/scene) |
|---|---|---|---|---|---|---|
| pB_12 | +0.174 | -0.018 | +0.0109 | +0.0217 | +0.0282 | 134.2 |
| sB_12 | +0.113 | -0.072 | +0.0097 | +0.0199 | +0.0251 | 141.8 |
| pI_12 | +0.172 | +0.001 | +0.0107 | +0.0197 | +0.0253 | 138.3 |
| sI_12 | +0.135 | +0.008 | +0.0096 | +0.0193 | +0.0235 | 134.8 |
| pA_12 | +0.120 | +0.000 | +0.0102 | +0.0190 | +0.0246 | 137.6 |
| pB_3 | +0.169 | +0.018 | +0.0101 | +0.0189 | +0.0256 | 25.7 |
| pC_12 | +0.073 | -0.103 | +0.0086 | +0.0189 | +0.0253 | 136.0 |
| sC_12 | +0.097 | -0.022 | +0.0096 | +0.0187 | +0.0232 | 135.8 |
| sB_3 | +0.157 | +0.026 | +0.0100 | +0.0187 | +0.0252 | 26.7 |
| sA_12 | +0.077 | -0.039 | +0.0092 | +0.0177 | +0.0223 | 135.9 |
| pC_3 | +0.133 | +0.030 | +0.0093 | +0.0171 | +0.0232 | 25.5 |
| sC_3 | +0.112 | +0.025 | +0.0090 | +0.0168 | +0.0229 | 26.3 |
| sI_3 | +0.116 | +0.043 | +0.0090 | +0.0166 | +0.0225 | 26.6 |
| pI_3 | +0.168 | +0.061 | +0.0089 | +0.0165 | +0.0221 | 25.3 |
| pA_3 | +0.106 | +0.032 | +0.0088 | +0.0161 | +0.0217 | 42.9 |
| sA_3 | +0.087 | +0.030 | +0.0086 | +0.0157 | +0.0214 | 26.4 |
| pB_1 | +0.132 | +0.073 | +0.0075 | +0.0136 | +0.0200 | 0.4 |
| pC_1 | +0.103 | +0.060 | +0.0069 | +0.0130 | +0.0191 | 0.4 |
| sB_1 | +0.135 | +0.065 | +0.0073 | +0.0127 | +0.0187 | 0.5 |
| sC_1 | +0.104 | +0.060 | +0.0066 | +0.0126 | +0.0187 | 0.5 |
| pI_1 | +0.118 | +0.072 | +0.0069 | +0.0124 | +0.0183 | 0.4 |
| pA_1 | +0.091 | +0.064 | +0.0064 | +0.0119 | +0.0176 | 16.6 |
| sA_1 | +0.073 | +0.054 | +0.0065 | +0.0119 | +0.0172 | 1.1 |
| sI_1 | +0.118 | +0.072 | +0.0064 | +0.0116 | +0.0169 | 0.5 |

**Val** (6 scenes)

| Arm | Front ΔPSNR (dB), mean | Front ΔPSNR (dB), median scene | Front ΔLPIPS | Shifted ΔLPIPS, new moments | Shifted ΔLPIPS, edit moments | Edit time (s/scene) |
|---|---|---|---|---|---|---|
| pB_12 | +0.147 | +0.164 | +0.0100 | +0.0286 | +0.0347 | 140.9 |
| sB_12 | +0.107 | +0.148 | +0.0084 | +0.0256 | +0.0304 | 145.8 |
| pI_12 | +0.154 | +0.199 | +0.0100 | +0.0259 | +0.0313 | 147.6 |
| sI_12 | +0.165 | +0.197 | +0.0096 | +0.0246 | +0.0287 | 147.4 |
| pA_12 | +0.141 | +0.194 | +0.0101 | +0.0244 | +0.0296 | 145.0 |
| pB_3 | +0.127 | +0.162 | +0.0093 | +0.0247 | +0.0306 | 26.9 |
| pC_12 | +0.083 | +0.124 | +0.0087 | +0.0258 | +0.0316 | 144.0 |
| sC_12 | +0.105 | +0.155 | +0.0099 | +0.0247 | +0.0290 | 147.2 |
| sB_3 | +0.139 | +0.188 | +0.0095 | +0.0241 | +0.0298 | 27.5 |
| sA_12 | +0.116 | +0.188 | +0.0097 | +0.0240 | +0.0284 | 147.1 |
| pC_3 | +0.105 | +0.145 | +0.0091 | +0.0222 | +0.0275 | 26.8 |
| sC_3 | +0.102 | +0.131 | +0.0090 | +0.0218 | +0.0273 | 27.5 |
| sI_3 | +0.116 | +0.127 | +0.0092 | +0.0214 | +0.0265 | 27.6 |
| pI_3 | +0.153 | +0.179 | +0.0090 | +0.0213 | +0.0263 | 26.0 |
| pA_3 | +0.119 | +0.150 | +0.0088 | +0.0209 | +0.0259 | 34.2 |
| sA_3 | +0.092 | +0.118 | +0.0088 | +0.0201 | +0.0252 | 27.3 |
| pB_1 | +0.094 | +0.113 | +0.0068 | +0.0175 | +0.0231 | 0.5 |
| pC_1 | +0.075 | +0.082 | +0.0066 | +0.0167 | +0.0221 | 0.5 |
| sB_1 | +0.092 | +0.112 | +0.0068 | +0.0164 | +0.0216 | 0.6 |
| sC_1 | +0.080 | +0.078 | +0.0064 | +0.0162 | +0.0215 | 0.6 |
| pI_1 | +0.099 | +0.108 | +0.0066 | +0.0160 | +0.0211 | 0.5 |
| pA_1 | +0.078 | +0.085 | +0.0064 | +0.0156 | +0.0206 | 18.7 |
| sA_1 | +0.076 | +0.076 | +0.0065 | +0.0152 | +0.0199 | 1.2 |
| sI_1 | +0.097 | +0.100 | +0.0064 | +0.0152 | +0.0199 | 0.6 |

## 2. Factor ablations: what each design choice changes, front vs shifted

Each factor compares arms that differ in **only that one choice** (e.g. `pB_3 − pA_3`), averaged over all such pairs. Verdict: **helps** / **hurts** if the average is more than 2 standard errors from zero, otherwise no clear change.

**Verdict on the sealed test scenes:**

| Factor | Front views: PSNR | Front views: LPIPS | Shifted views: LPIPS |
|---|---|---|---|
| More rollout edits (3 vs 1, 12 vs 3, 12 vs 1) | no clear change | **helps** | **helps** |
| Image + camera features vs gradients only (B vs A) | no clear change | no clear change | **helps** |
| Add camera/pose features (C vs A, B vs I) | no clear change | no clear change | **helps** |
| Add image (VGG) features (I vs A, B vs C) | no clear change | no clear change | **helps** |
| Image features instead of camera features (I vs C) | **helps** | no clear change | no clear change |
| Sparse U-Net (6.7M) instead of plain U-Net (0.13M) (s vs p) | no clear change | no clear change | **hurts** |

**Numbers, test** (8 scenes; wins = (scene, pair) comparisons where the change helped)

| Factor | Pairs | Front ΔPSNR (dB) | Front ΔLPIPS | Shifted ΔLPIPS | Shifted wins |
|---|---|---|---|---|---|
| More rollout edits (3 vs 1, 12 vs 3, 12 vs 1) | 24 | +0.007 ± 0.062 | +0.0020 ± 0.0006 | +0.0046 ± 0.0008 | 188/192 |
| Image + camera features vs gradients only (B vs A) | 6 | +0.054 ± 0.071 | +0.0010 ± 0.0007 | +0.0022 ± 0.0004 | 47/48 |
| Add camera/pose features (C vs A, B vs I) | 12 | +0.010 ± 0.035 | +0.0003 ± 0.0003 | +0.0012 ± 0.0003 | 87/96 |
| Add image (VGG) features (I vs A, B vs C) | 12 | +0.044 ± 0.037 | +0.0006 ± 0.0004 | +0.0010 ± 0.0002 | 80/96 |
| Image features instead of camera features (I vs C) | 6 | +0.034 ± 0.006 | +0.0003 ± 0.0002 | -0.0001 ± 0.0002 | 21/48 |
| Sparse U-Net (6.7M) instead of plain U-Net (0.13M) (s vs p) | 12 | -0.019 ± 0.017 | -0.0003 ± 0.0002 | -0.0006 ± 0.0001 | 24/96 |

**Numbers, val** (6 scenes; wins = (scene, pair) comparisons where the change helped)

| Factor | Pairs | Front ΔPSNR (dB) | Front ΔLPIPS | Shifted ΔLPIPS | Shifted wins |
|---|---|---|---|---|---|
| More rollout edits (3 vs 1, 12 vs 3, 12 vs 1) | 24 | +0.027 ± 0.028 | +0.0020 ± 0.0003 | +0.0062 ± 0.0016 | 141/144 |
| Image + camera features vs gradients only (B vs A) | 6 | +0.014 ± 0.016 | +0.0001 ± 0.0002 | +0.0028 ± 0.0007 | 34/36 |
| Add camera/pose features (C vs A, B vs I) | 12 | -0.012 ± 0.011 | -0.0000 ± 0.0001 | +0.0017 ± 0.0004 | 65/72 |
| Add image (VGG) features (I vs A, B vs C) | 12 | +0.026 ± 0.005 | +0.0001 ± 0.0001 | +0.0011 ± 0.0003 | 58/72 |
| Image features instead of camera features (I vs C) | 6 | +0.039 ± 0.007 | +0.0002 ± 0.0001 | -0.0005 ± 0.0002 | 10/36 |
| Sparse U-Net (6.7M) instead of plain U-Net (0.13M) (s vs p) | 12 | -0.007 ± 0.007 | -0.0001 ± 0.0001 | -0.0009 ± 0.0002 | 13/72 |

<details><summary>More rollout edits (3 vs 1, 12 vs 3, 12 vs 1): every pair</summary>

| Pair | Val front ΔPSNR | Val front ΔLPIPS | Val shifted ΔLPIPS | Test front ΔPSNR | Test front ΔLPIPS | Test shifted ΔLPIPS | Test shifted wins |
|---|---|---|---|---|---|---|---|
| `pA_3 − pA_1` | +0.041 | +0.0024 | +0.0054 | +0.015 | +0.0024 | +0.0042 | 8/8 |
| `pA_12 − pA_3` | +0.022 | +0.0013 | +0.0035 | +0.014 | +0.0014 | +0.0029 | 8/8 |
| `pA_12 − pA_1` | +0.064 | +0.0037 | +0.0088 | +0.030 | +0.0038 | +0.0071 | 8/8 |
| `pI_3 − pI_1` | +0.054 | +0.0023 | +0.0052 | +0.049 | +0.0020 | +0.0041 | 8/8 |
| `pI_12 − pI_3` | +0.001 | +0.0011 | +0.0047 | +0.005 | +0.0018 | +0.0032 | 8/8 |
| `pI_12 − pI_1` | +0.055 | +0.0034 | +0.0099 | +0.054 | +0.0038 | +0.0073 | 8/8 |
| `pC_3 − pC_1` | +0.031 | +0.0025 | +0.0055 | +0.030 | +0.0024 | +0.0042 | 8/8 |
| `pC_12 − pC_3` | -0.022 | -0.0003 | +0.0035 | -0.060 | -0.0007 | +0.0017 | 6/8 |
| `pC_12 − pC_1` | +0.009 | +0.0022 | +0.0091 | -0.030 | +0.0017 | +0.0059 | 8/8 |
| `pB_3 − pB_1` | +0.033 | +0.0025 | +0.0072 | +0.037 | +0.0026 | +0.0053 | 8/8 |
| `pB_12 − pB_3` | +0.019 | +0.0006 | +0.0038 | +0.005 | +0.0008 | +0.0028 | 8/8 |
| `pB_12 − pB_1` | +0.052 | +0.0031 | +0.0110 | +0.041 | +0.0034 | +0.0081 | 8/8 |
| `sA_3 − sA_1` | +0.016 | +0.0023 | +0.0049 | +0.013 | +0.0021 | +0.0039 | 8/8 |
| `sA_12 − sA_3` | +0.024 | +0.0009 | +0.0040 | -0.009 | +0.0005 | +0.0020 | 7/8 |
| `sA_12 − sA_1` | +0.040 | +0.0032 | +0.0089 | +0.004 | +0.0026 | +0.0059 | 8/8 |
| `sI_3 − sI_1` | +0.019 | +0.0028 | +0.0062 | -0.002 | +0.0026 | +0.0050 | 8/8 |
| `sI_12 − sI_3` | +0.049 | +0.0004 | +0.0032 | +0.018 | +0.0005 | +0.0027 | 8/8 |
| `sI_12 − sI_1` | +0.068 | +0.0032 | +0.0095 | +0.016 | +0.0031 | +0.0077 | 8/8 |
| `sC_3 − sC_1` | +0.021 | +0.0026 | +0.0056 | +0.009 | +0.0024 | +0.0042 | 8/8 |
| `sC_12 − sC_3` | +0.004 | +0.0009 | +0.0029 | -0.015 | +0.0006 | +0.0019 | 8/8 |
| `sC_12 − sC_1` | +0.025 | +0.0035 | +0.0085 | -0.006 | +0.0030 | +0.0061 | 8/8 |
| `sB_3 − sB_1` | +0.047 | +0.0028 | +0.0077 | +0.022 | +0.0027 | +0.0060 | 8/8 |
| `sB_12 − sB_3` | -0.032 | -0.0011 | +0.0015 | -0.044 | -0.0003 | +0.0012 | 7/8 |
| `sB_12 − sB_1` | +0.015 | +0.0017 | +0.0092 | -0.021 | +0.0025 | +0.0072 | 8/8 |

</details>

<details><summary>Image + camera features vs gradients only (B vs A): every pair</summary>

| Pair | Val front ΔPSNR | Val front ΔLPIPS | Val shifted ΔLPIPS | Test front ΔPSNR | Test front ΔLPIPS | Test shifted ΔLPIPS | Test shifted wins |
|---|---|---|---|---|---|---|---|
| `pB_1 − pA_1` | +0.017 | +0.0004 | +0.0020 | +0.042 | +0.0011 | +0.0017 | 8/8 |
| `sB_1 − sA_1` | +0.016 | +0.0002 | +0.0012 | +0.061 | +0.0007 | +0.0008 | 8/8 |
| `pB_3 − pA_3` | +0.009 | +0.0005 | +0.0038 | +0.063 | +0.0013 | +0.0028 | 8/8 |
| `sB_3 − sA_3` | +0.047 | +0.0007 | +0.0040 | +0.070 | +0.0013 | +0.0030 | 8/8 |
| `pB_12 − pA_12` | +0.005 | -0.0001 | +0.0042 | +0.053 | +0.0007 | +0.0027 | 8/8 |
| `sB_12 − sA_12` | -0.010 | -0.0013 | +0.0016 | +0.036 | +0.0006 | +0.0022 | 7/8 |

</details>

<details><summary>Add camera/pose features (C vs A, B vs I): every pair</summary>

| Pair | Val front ΔPSNR | Val front ΔLPIPS | Val shifted ΔLPIPS | Test front ΔPSNR | Test front ΔLPIPS | Test shifted ΔLPIPS | Test shifted wins |
|---|---|---|---|---|---|---|---|
| `pC_1 − pA_1` | -0.003 | +0.0002 | +0.0011 | +0.012 | +0.0005 | +0.0010 | 8/8 |
| `sC_1 − sA_1` | +0.004 | -0.0001 | +0.0010 | +0.030 | +0.0000 | +0.0007 | 8/8 |
| `pC_3 − pA_3` | -0.014 | +0.0003 | +0.0013 | +0.027 | +0.0005 | +0.0010 | 7/8 |
| `sC_3 − sA_3` | +0.009 | +0.0002 | +0.0017 | +0.026 | +0.0003 | +0.0011 | 7/8 |
| `pC_12 − pA_12` | -0.058 | -0.0013 | +0.0014 | -0.048 | -0.0016 | -0.0002 | 4/8 |
| `sC_12 − sA_12` | -0.011 | +0.0002 | +0.0007 | +0.020 | +0.0004 | +0.0009 | 7/8 |
| `pB_1 − pI_1` | -0.005 | +0.0002 | +0.0015 | +0.014 | +0.0006 | +0.0012 | 8/8 |
| `sB_1 − sI_1` | -0.005 | +0.0003 | +0.0013 | +0.017 | +0.0008 | +0.0010 | 7/8 |
| `pB_3 − pI_3` | -0.025 | +0.0004 | +0.0035 | +0.001 | +0.0012 | +0.0024 | 8/8 |
| `sB_3 − sI_3` | +0.023 | +0.0003 | +0.0027 | +0.041 | +0.0010 | +0.0021 | 8/8 |
| `pB_12 − pI_12` | -0.007 | -0.0001 | +0.0026 | +0.001 | +0.0001 | +0.0020 | 8/8 |
| `sB_12 − sI_12` | -0.058 | -0.0012 | +0.0010 | -0.021 | +0.0002 | +0.0006 | 7/8 |

</details>

<details><summary>Add image (VGG) features (I vs A, B vs C): every pair</summary>

| Pair | Val front ΔPSNR | Val front ΔLPIPS | Val shifted ΔLPIPS | Test front ΔPSNR | Test front ΔLPIPS | Test shifted ΔLPIPS | Test shifted wins |
|---|---|---|---|---|---|---|---|
| `pI_1 − pA_1` | +0.021 | +0.0002 | +0.0004 | +0.027 | +0.0005 | +0.0005 | 8/8 |
| `sI_1 − sA_1` | +0.021 | -0.0001 | -0.0000 | +0.045 | -0.0001 | -0.0002 | 2/8 |
| `pI_3 − pA_3` | +0.034 | +0.0001 | +0.0003 | +0.062 | +0.0002 | +0.0004 | 6/8 |
| `sI_3 − sA_3` | +0.024 | +0.0005 | +0.0013 | +0.029 | +0.0004 | +0.0009 | 8/8 |
| `pI_12 − pA_12` | +0.013 | -0.0000 | +0.0015 | +0.052 | +0.0005 | +0.0007 | 5/8 |
| `sI_12 − sA_12` | +0.048 | -0.0001 | +0.0006 | +0.057 | +0.0004 | +0.0016 | 8/8 |
| `pB_1 − pC_1` | +0.020 | +0.0002 | +0.0009 | +0.029 | +0.0006 | +0.0006 | 8/8 |
| `sB_1 − sC_1` | +0.012 | +0.0003 | +0.0002 | +0.031 | +0.0007 | +0.0001 | 4/8 |
| `pB_3 − pC_3` | +0.022 | +0.0002 | +0.0025 | +0.036 | +0.0008 | +0.0018 | 8/8 |
| `sB_3 − sC_3` | +0.037 | +0.0005 | +0.0023 | +0.045 | +0.0010 | +0.0019 | 8/8 |
| `pB_12 − pC_12` | +0.063 | +0.0012 | +0.0028 | +0.101 | +0.0023 | +0.0028 | 8/8 |
| `sB_12 − sC_12` | +0.001 | -0.0015 | +0.0009 | +0.016 | +0.0002 | +0.0012 | 7/8 |

</details>

<details><summary>Image features instead of camera features (I vs C): every pair</summary>

| Pair | Val front ΔPSNR | Val front ΔLPIPS | Val shifted ΔLPIPS | Test front ΔPSNR | Test front ΔLPIPS | Test shifted ΔLPIPS | Test shifted wins |
|---|---|---|---|---|---|---|---|
| `pI_1 − pC_1` | +0.024 | +0.0000 | -0.0007 | +0.015 | +0.0001 | -0.0006 | 1/8 |
| `sI_1 − sC_1` | +0.017 | -0.0000 | -0.0010 | +0.015 | -0.0001 | -0.0009 | 1/8 |
| `pI_3 − pC_3` | +0.048 | -0.0001 | -0.0010 | +0.035 | -0.0004 | -0.0006 | 1/8 |
| `sI_3 − sC_3` | +0.014 | +0.0002 | -0.0004 | +0.004 | +0.0001 | -0.0002 | 6/8 |
| `pI_12 − pC_12` | +0.070 | +0.0013 | +0.0002 | +0.100 | +0.0021 | +0.0008 | 5/8 |
| `sI_12 − sC_12` | +0.059 | -0.0003 | -0.0001 | +0.037 | -0.0000 | +0.0006 | 7/8 |

</details>

<details><summary>Sparse U-Net (6.7M) instead of plain U-Net (0.13M) (s vs p): every pair</summary>

| Pair | Val front ΔPSNR | Val front ΔLPIPS | Val shifted ΔLPIPS | Test front ΔPSNR | Test front ΔLPIPS | Test shifted ΔLPIPS | Test shifted wins |
|---|---|---|---|---|---|---|---|
| `sA_1 − pA_1` | -0.001 | +0.0001 | -0.0004 | -0.018 | +0.0001 | -0.0001 | 5/8 |
| `sI_1 − pI_1` | -0.002 | -0.0002 | -0.0009 | +0.000 | -0.0005 | -0.0008 | 1/8 |
| `sC_1 − pC_1` | +0.006 | -0.0002 | -0.0005 | +0.001 | -0.0003 | -0.0004 | 1/8 |
| `sB_1 − pB_1` | -0.002 | -0.0001 | -0.0011 | +0.002 | -0.0002 | -0.0009 | 0/8 |
| `sA_3 − pA_3` | -0.026 | -0.0000 | -0.0009 | -0.019 | -0.0001 | -0.0004 | 0/8 |
| `sI_3 − pI_3` | -0.037 | +0.0003 | +0.0001 | -0.051 | +0.0001 | +0.0001 | 3/8 |
| `sC_3 − pC_3` | -0.003 | -0.0001 | -0.0004 | -0.020 | -0.0003 | -0.0003 | 4/8 |
| `sB_3 − pB_3` | +0.012 | +0.0002 | -0.0007 | -0.012 | -0.0001 | -0.0002 | 2/8 |
| `sA_12 − pA_12` | -0.025 | -0.0004 | -0.0004 | -0.043 | -0.0010 | -0.0013 | 0/8 |
| `sI_12 − pI_12` | +0.011 | -0.0005 | -0.0013 | -0.038 | -0.0012 | -0.0004 | 3/8 |
| `sC_12 − pC_12` | +0.022 | +0.0012 | -0.0010 | +0.025 | +0.0010 | -0.0002 | 4/8 |
| `sB_12 − pB_12` | -0.040 | -0.0015 | -0.0029 | -0.060 | -0.0012 | -0.0018 | 1/8 |

</details>

## 3. Per scene: before → after (raw scores)

Raw values, so you can see the size of the change on each scene. Front PSNR: higher is better; LPIPS: lower is better.

**pB_12, test**

| Scene | Run 2 trained on it? | Front PSNR (dB) | Front LPIPS | Shifted LPIPS, new moments | Shifted LPIPS, edit moments |
|---|---|---|---|---|---|
| 007 | no | 31.21 → 31.28 (+0.07) | 0.2375 → 0.2265 | 0.2768 → 0.2628 | 0.2754 → 0.2569 |
| 103 | yes | 27.33 → 27.36 (+0.03) | 0.2235 → 0.2131 | 0.2482 → 0.2307 | 0.2556 → 0.2313 |
| 145 | yes | 27.71 → 27.57 (-0.14) | 0.1817 → 0.1740 | 0.3379 → 0.3040 | 0.3405 → 0.2993 |
| 267 | no | 29.53 → 29.47 (-0.06) | 0.2086 → 0.1965 | 0.2436 → 0.2266 | 0.2511 → 0.2288 |
| 416 | no | 21.41 → 23.09 (+1.68) | 0.5545 → 0.5377 | 0.4606 → 0.4462 | 0.4646 → 0.4414 |
| 432 | no | 27.70 → 27.59 (-0.11) | 0.1838 → 0.1778 | 0.2657 → 0.2375 | 0.2635 → 0.2279 |
| 567 | no | 27.33 → 27.36 (+0.03) | 0.1560 → 0.1494 | 0.2459 → 0.2155 | 0.2501 → 0.2144 |
| 749 | yes | 33.01 → 32.89 (-0.11) | 0.3089 → 0.2924 | 0.3559 → 0.3379 | 0.3573 → 0.3323 |

**pB_12, val**

| Scene | Run 2 trained on it? | Front PSNR (dB) | Front LPIPS | Shifted LPIPS, new moments | Shifted LPIPS, edit moments |
|---|---|---|---|---|---|
| 016 | yes | 30.41 → 30.54 (+0.13) | 0.1367 → 0.1284 | 0.2361 → 0.2058 | 0.2345 → 0.1992 |
| 258 | no | 30.07 → 30.27 (+0.20) | 0.1375 → 0.1287 | 0.2589 → 0.2184 | 0.2623 → 0.2185 |
| 325 | yes | 21.39 → 21.73 (+0.34) | 0.2364 → 0.2257 | 0.3394 → 0.2957 | 0.3347 → 0.2807 |
| 485 | yes | 27.59 → 27.64 (+0.05) | 0.2870 → 0.2760 | 0.2899 → 0.2664 | 0.2871 → 0.2573 |
| 724 | no | 30.40 → 30.30 (-0.10) | 0.1622 → 0.1526 | 0.2276 → 0.2078 | 0.2340 → 0.2076 |
| 775 | no | 27.86 → 28.12 (+0.27) | 0.2382 → 0.2270 | 0.2653 → 0.2518 | 0.2649 → 0.2459 |

**sB_12, test**

| Scene | Run 2 trained on it? | Front PSNR (dB) | Front LPIPS | Shifted LPIPS, new moments | Shifted LPIPS, edit moments |
|---|---|---|---|---|---|
| 007 | no | 31.21 → 31.26 (+0.05) | 0.2375 → 0.2265 | 0.2768 → 0.2634 | 0.2754 → 0.2589 |
| 103 | yes | 27.33 → 27.30 (-0.02) | 0.2235 → 0.2151 | 0.2482 → 0.2343 | 0.2556 → 0.2361 |
| 145 | yes | 27.71 → 27.44 (-0.27) | 0.1817 → 0.1761 | 0.3379 → 0.3063 | 0.3405 → 0.3019 |
| 267 | no | 29.53 → 29.41 (-0.12) | 0.2086 → 0.1979 | 0.2436 → 0.2284 | 0.2511 → 0.2317 |
| 416 | no | 21.41 → 22.95 (+1.54) | 0.5545 → 0.5373 | 0.4606 → 0.4461 | 0.4646 → 0.4446 |
| 432 | no | 27.70 → 27.57 (-0.12) | 0.1838 → 0.1801 | 0.2657 → 0.2397 | 0.2635 → 0.2316 |
| 567 | no | 27.33 → 27.34 (+0.00) | 0.1560 → 0.1500 | 0.2459 → 0.2182 | 0.2501 → 0.2180 |
| 749 | yes | 33.01 → 32.85 (-0.15) | 0.3089 → 0.2937 | 0.3559 → 0.3389 | 0.3573 → 0.3344 |

**sB_12, val**

| Scene | Run 2 trained on it? | Front PSNR (dB) | Front LPIPS | Shifted LPIPS, new moments | Shifted LPIPS, edit moments |
|---|---|---|---|---|---|
| 016 | yes | 30.41 → 30.53 (+0.12) | 0.1367 → 0.1296 | 0.2361 → 0.2082 | 0.2345 → 0.2031 |
| 258 | no | 30.07 → 30.25 (+0.18) | 0.1375 → 0.1298 | 0.2589 → 0.2210 | 0.2623 → 0.2216 |
| 325 | yes | 21.39 → 21.70 (+0.31) | 0.2364 → 0.2278 | 0.3394 → 0.2989 | 0.3347 → 0.2864 |
| 485 | yes | 27.59 → 27.59 (+0.01) | 0.2870 → 0.2786 | 0.2899 → 0.2705 | 0.2871 → 0.2624 |
| 724 | no | 30.40 → 30.21 (-0.20) | 0.1622 → 0.1538 | 0.2276 → 0.2112 | 0.2340 → 0.2125 |
| 775 | no | 27.86 → 28.07 (+0.22) | 0.2382 → 0.2279 | 0.2653 → 0.2535 | 0.2649 → 0.2491 |

## 4. Scenes Run 2 was / was not fine-tuned on

Run 2 (the LiDAR-fine-tuned Difix teacher) was trained on some of these scenes (val 016 325 485; test 103 145 749). If ENet only copied an over-fitted teacher, its gains would shrink on scenes Run 2 never saw. They do not: shifted and front LPIPS gains are similar in both groups. The front-PSNR gap between the groups on test comes mostly from scene 416 (in the 'no' group), see section 3.

| Arm | Split | Run 2 trained on scene? | n | Front ΔPSNR (dB) | Front ΔLPIPS | Shifted ΔLPIPS |
|---|---|---|---|---|---|---|
| pB_12 | val | yes | 3 | +0.173 | +0.0101 | +0.0325 |
| pB_12 | val | no | 3 | +0.120 | +0.0098 | +0.0246 |
| pB_12 | test | yes | 3 | -0.075 | +0.0115 | +0.0231 |
| pB_12 | test | no | 5 | +0.323 | +0.0105 | +0.0208 |
| sB_12 | val | yes | 3 | +0.146 | +0.0080 | +0.0293 |
| sB_12 | val | no | 3 | +0.068 | +0.0088 | +0.0220 |
| sB_12 | test | yes | 3 | -0.149 | +0.0097 | +0.0208 |
| sB_12 | test | no | 5 | +0.270 | +0.0097 | +0.0194 |
| pB_3 | val | yes | 3 | +0.135 | +0.0099 | +0.0284 |
| pB_3 | val | no | 3 | +0.119 | +0.0087 | +0.0211 |
| pB_3 | test | yes | 3 | -0.021 | +0.0106 | +0.0198 |
| pB_3 | test | no | 5 | +0.283 | +0.0098 | +0.0184 |
| pB_1 | val | yes | 3 | +0.093 | +0.0074 | +0.0203 |
| pB_1 | val | no | 3 | +0.096 | +0.0063 | +0.0148 |
| pB_1 | test | yes | 3 | +0.036 | +0.0078 | +0.0139 |
| pB_1 | test | no | 5 | +0.190 | +0.0073 | +0.0134 |

## 5. Related results from other stages (not part of this sealed test)

**Stage 23, published baseline (val 6 scenes only, same scores, vs unedited):**

| Method | Front ΔPSNR (dB) | Front ΔLPIPS | Shifted ΔLPIPS | Time/scene |
|---|---|---|---|---|
| Difix3D (3D distillation, our re-implementation) | +0.515 | +0.0117 | +0.0103 | ~28 min |
| Difix3D+ (Difix3D + 2D Difix pass on every frame) | −0.604 | +0.0279 | +0.0720 | ~28 min + per frame |
| Adam30 (our per-scene optimisation toward Run 2) | +0.174 | +0.0161 | +0.0317 | — |
| ENet sI_12 (section 1) | +0.165 | +0.0096 | +0.0246 | ~2.5 min |

Difix3D is better on **front** views on average (real photos). The **shifted** score is measured against Run 2 (our teacher), so it favours Adam30 and ENet over Difix3D and cannot settle the shifted-view comparison on its own; the FID section below compares realism against real photos instead, which has no such bias.

**Stage 23 baseline on the 8 sealed test scenes** (added after the weight lock with Stage 23's settings unchanged; nothing was tuned on these scenes; ENet rows re-scored in the same run; vs unedited):

| Method | Front ΔPSNR (dB), mean | Front ΔPSNR (dB), median scene | Front ΔLPIPS | Shifted ΔLPIPS |
|---|---|---|---|---|
| Difix3D | +0.408 | +0.439 | +0.0168 | +0.0009 |
| Difix3D+ | -0.224 | -0.512 | +0.0590 | +0.0823 |
| Difix 2D only | -0.233 | -0.512 | +0.0561 | +0.1026 |
| Adam30 | +0.093 | +0.076 | +0.0168 | +0.0206 |
| ENet pB_12 | +0.174 | -0.018 | +0.0109 | +0.0217 |
| ENet sB_12 | +0.113 | -0.071 | +0.0097 | +0.0199 |
| ENet pB_3 | +0.169 | +0.018 | +0.0101 | +0.0189 |
| ENet pB_1 | +0.132 | +0.073 | +0.0075 | +0.0136 |

**Stage 24, training longer / regularising sB_12 (in progress, val 6 scenes, vs unedited):**

| Checkpoint | Front ΔPSNR (dB) | Front ΔLPIPS | Shifted ΔLPIPS |
|---|---|---|---|
| Stage 22 sB_12 (step 2000, reference) | +0.106 | +0.0084 | +0.0256 |
| reg (AdamW + cosine LR + EMA), step 1000, EMA weights | +0.134 | +0.0087 | +0.0280 |
| long (same Adam, continued), step 2500 | +0.006 | +0.0066 | +0.0293 |

reg is still training (to step 2000); differences under ~0.05 dB are within noise for 6 scenes. `long` gains a little on shifted views but loses front PSNR (it drifts toward Run 2 and away from the real photos) and is paused.

## 6. FID / KID against real photos: how close is ENet to Difix3D?

Same images and Inception scoring as Stage 23, so the Difix rows are directly comparable. **Lower is better** for both FID and KID. Do not compare numbers *between* the tables below: they use different scenes and sample sizes.

| Score | View type | Rendered images | Real reference images |
|---|---|---|---|
| Front FID | **front** (0 m) | renders at the 10 held-out frames per scene | the same withheld real photos |
| Shifted FID, new moments | **shifted** ±3 m | 16 views per scene at the 8 moments ENet never saw | all 100 recorded front photos per scene |
| **Shifted FID, dense** (main number) | **shifted** ±3 m | 100 views per scene: every 2nd frame, both sides | all 100 recorded front photos per scene |

Shifted FID asks *"do the ±3 m renders look like real photos of this street?"*: it compares the two sets of images as distributions, because no real photo exists at the shifted pose. It is therefore a realism score, not a paired accuracy score, and it does not favour our teacher the way shifted LPIPS does.

### Val, 6 scenes: 016, 258, 325, 485, 724, 775

**Gap to Difix3D (shifted dense FID, 600 vs 600 images):** unedited 65.1, Difix3D 45.8. The best ENet arm, **pB_12**, reaches 55.5, i.e. it closes **49%** of the unedited→Difix3D gap; ENet arms range from 27% to 49%. Difix3D+ (37.5) also repaints every displayed frame in 2D.
By KID: best ENet 12.06 ± 1.05 vs Difix3D 8.23 ± 0.91 (×1000), a difference of 3.6 standard deviations.

| Method | Front FID | Shifted FID, new moments | **Shifted FID, dense** | Shifted KID ×1000, dense (± std) | Share of Difix3D gap closed (dense FID) |
|---|---|---|---|---|---|
| Unedited (clean reconstruction) | 29.4 | 79.2 | **65.1** | 17.71 ± 1.01 | — |
| ENet pB_12 | 29.0 | 70.8 | **55.5** | 12.06 ± 1.05 | 49% |
| ENet pC_12 | 29.4 | 71.2 | **56.1** | 12.60 ± 1.01 | 46% |
| ENet pI_12 | 28.9 | 71.4 | **56.3** | 12.78 ± 1.05 | 46% |
| ENet sC_12 | 28.6 | 71.3 | **56.5** | 12.62 ± 0.93 | 44% |
| ENet sI_12 | 29.0 | 71.4 | **56.6** | 12.80 ± 0.84 | 44% |
| ENet sB_12 | 28.9 | 71.3 | **56.6** | 12.42 ± 0.93 | 44% |
| ENet pA_12 | 28.8 | 72.0 | **56.8** | 12.83 ± 1.03 | 43% |
| ENet sA_12 | 29.0 | 71.3 | **56.9** | 13.04 ± 0.96 | 42% |
| ENet sB_3 | 29.1 | 71.8 | **57.2** | 13.36 ± 1.09 | 41% |
| ENet pB_3 | 29.3 | 72.4 | **57.4** | 13.46 ± 0.96 | 40% |
| ENet sC_3 | 28.8 | 72.3 | **57.5** | 13.40 ± 0.96 | 39% |
| ENet pC_3 | 28.4 | 72.7 | **57.5** | 13.64 ± 0.83 | 39% |
| ENet sI_3 | 29.0 | 72.9 | **58.3** | 13.98 ± 1.09 | 35% |
| ENet pI_3 | 28.7 | 73.3 | **58.4** | 14.12 ± 1.03 | 35% |
| ENet pA_3 | 28.5 | 73.4 | **58.4** | 13.93 ± 0.96 | 35% |
| ENet sA_3 | 28.9 | 73.1 | **58.5** | 13.82 ± 1.06 | 34% |
| ENet pB_1 | 29.2 | 73.4 | **58.7** | 14.43 ± 1.04 | 33% |
| ENet pC_1 | 28.8 | 73.8 | **59.1** | 14.24 ± 1.06 | 31% |
| ENet sC_1 | 28.8 | 74.0 | **59.3** | 14.40 ± 1.13 | 30% |
| ENet sB_1 | 29.0 | 74.1 | **59.4** | 14.43 ± 1.01 | 30% |
| ENet pI_1 | 28.9 | 74.3 | **59.7** | 14.62 ± 1.01 | 28% |
| ENet sI_1 | 28.4 | 74.7 | **59.9** | 14.79 ± 1.01 | 27% |
| ENet sA_1 | 28.7 | 74.4 | **59.9** | 14.76 ± 1.00 | 27% |
| ENet pA_1 | 28.8 | 74.5 | **59.9** | 14.80 ± 1.05 | 27% |
| Adam30 (our per-scene optimisation toward Run 2) | 25.7 | 65.4 | **49.5** | 8.82 ± 0.95 | 81% |
| Difix3D (3D distillation) | 20.8 | 63.2 | **45.8** | 8.23 ± 0.91 | 100% |
| Difix 2D only (on the unedited renders) | 20.8 | 51.8 | **37.4** | 4.54 ± 0.70 | 144% |
| Difix3D+ (Difix3D + 2D Difix on every frame) | 20.3 | 50.5 | **37.5** | 4.64 ± 0.91 | 143% |
| Run 2 repaired images (2D, the teacher) | — | 55.6 | **41.4** | 6.89 ± 0.93 | — |

By edit count (shifted dense FID): 12 edits: 55.5–56.9; 3 edits: 57.2–58.5; 1 edit: 58.7–59.9. Arms with the same edit count lie within about 1 FID of each other and their KID ± std ranges overlap. Front FID uses only 60 images per method, so use front PSNR/LPIPS (sections 1–3) for front views.

### Test, 8 sealed scenes: 007, 103, 145, 267, 416, 432, 567, 749

_Test-scene FID and the test-scene Difix rows were added after the weight lock, with the same settings as on val; nothing was tuned on these scenes._

**Gap to Difix3D (shifted dense FID, 800 vs 800 images):** unedited 73.7, Difix3D 58.1. The best ENet arm, **pB_12**, reaches 66.1, i.e. it closes **49%** of the unedited→Difix3D gap; ENet arms range from 25% to 49%. Difix3D+ (34.6) also repaints every displayed frame in 2D.
By KID: best ENet 20.31 ± 1.62 vs Difix3D 14.01 ± 1.40 (×1000), a difference of 3.9 standard deviations.

| Method | Front FID | Shifted FID, new moments | **Shifted FID, dense** | Shifted KID ×1000, dense (± std) | Share of Difix3D gap closed (dense FID) |
|---|---|---|---|---|---|
| Unedited (clean reconstruction) | 49.8 | 90.8 | **73.7** | 24.55 ± 1.51 | — |
| ENet pB_12 | 50.1 | 84.7 | **66.1** | 20.31 ± 1.62 | 49% |
| ENet sI_12 | 50.2 | 84.5 | **66.6** | 20.54 ± 1.66 | 45% |
| ENet sB_12 | 50.2 | 86.3 | **67.1** | 21.33 ± 1.52 | 43% |
| ENet pI_12 | 50.6 | 85.5 | **67.1** | 20.90 ± 1.62 | 43% |
| ENet sB_3 | 49.9 | 85.7 | **67.3** | 21.00 ± 1.66 | 41% |
| ENet pC_12 | 50.7 | 86.6 | **67.3** | 21.30 ± 1.53 | 41% |
| ENet pB_3 | 49.3 | 85.8 | **67.4** | 20.89 ± 1.62 | 40% |
| ENet sC_12 | 51.3 | 85.9 | **67.5** | 20.92 ± 1.36 | 40% |
| ENet pA_12 | 50.1 | 86.4 | **67.5** | 21.03 ± 1.74 | 40% |
| ENet pC_3 | 49.0 | 85.7 | **67.6** | 20.97 ± 1.56 | 39% |
| ENet sA_12 | 51.5 | 86.8 | **67.9** | 21.49 ± 1.66 | 37% |
| ENet sC_3 | 50.2 | 86.2 | **68.1** | 21.55 ± 1.65 | 36% |
| ENet pA_3 | 49.1 | 86.4 | **68.3** | 21.42 ± 1.69 | 35% |
| ENet sI_3 | 50.1 | 86.7 | **68.4** | 20.99 ± 1.59 | 34% |
| ENet pI_3 | 49.1 | 86.9 | **68.4** | 21.16 ± 1.61 | 34% |
| ENet sA_3 | 49.7 | 86.7 | **68.4** | 21.09 ± 1.51 | 34% |
| ENet pB_1 | 48.6 | 86.7 | **68.8** | 21.67 ± 1.67 | 31% |
| ENet sC_1 | 49.5 | 86.7 | **68.8** | 21.32 ± 1.54 | 31% |
| ENet pC_1 | 49.3 | 86.9 | **69.0** | 21.97 ± 1.69 | 30% |
| ENet sB_1 | 49.2 | 87.2 | **69.5** | 21.87 ± 1.49 | 27% |
| ENet pA_1 | 49.2 | 87.2 | **69.5** | 21.94 ± 1.64 | 27% |
| ENet sA_1 | 49.2 | 87.6 | **69.6** | 21.95 ± 1.43 | 27% |
| ENet pI_1 | 48.9 | 87.6 | **69.6** | 22.33 ± 1.58 | 27% |
| ENet sI_1 | 49.3 | 87.6 | **69.9** | 21.83 ± 1.57 | 25% |
| Adam30 (our per-scene optimisation toward Run 2) | 50.6 | 85.2 | **62.4** | 17.77 ± 1.36 | 73% |
| Difix3D (3D distillation) | 46.1 | 80.0 | **58.1** | 14.01 ± 1.40 | 100% |
| Difix 2D only (on the unedited renders) | 26.4 | 51.2 | **35.4** | 4.73 ± 0.63 | 245% |
| Difix3D+ (Difix3D + 2D Difix on every frame) | 27.0 | 51.0 | **34.6** | 4.65 ± 0.59 | 250% |
| Run 2 repaired images (2D, the teacher) | — | 56.3 | **40.2** | 8.34 ± 0.91 | — |

By edit count (shifted dense FID): 12 edits: 66.1–67.9; 3 edits: 67.3–68.4; 1 edit: 68.8–69.9. Arms with the same edit count lie within about 1 FID of each other and their KID ± std ranges overlap. Front FID uses only 80 images per method, so use front PSNR/LPIPS (sections 1–3) for front views.

FID at these sample sizes is biased upward compared with large-sample FID in papers; compare rows only within one table.

## 7. What was *not* varied in Stage 22

These were fixed for all 24 arms, so this file says nothing about their individual effect: clean sky, editing rigid (vehicle) Gaussians, asymmetric parameter bounds, step supervision, 2000 training updates, Adam at a constant 1e-3 learning rate with no weight decay / dropout / EMA, 34 training scenes.
