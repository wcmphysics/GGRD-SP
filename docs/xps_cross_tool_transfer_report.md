# Technical Report: Out-of-Distribution Cross-Tool XPS Transfer (`PMG` → `PMG_E`)

## Executive Summary

| Topic | Core Takeaway |
| :--- | :--- |
| **1. "Subtracted Peak" Troughs** | Even without zero-clipping, additive residual learning ($\hat{I}_B = I_A + \Delta_{\text{QC}}$) and negative cross-peak conv weights subtract a fixed QC peak/flank template $-\Delta_{\text{QC}}(E)$ from `PMG_E`, carving peak-shaped bites out of the transformed spectrum. |
| **2. Local Shift, Broadening & Superposition** | Small energy shifts ($\Delta E$) act via the 1st derivative ($\partial I / \partial E$) and Gaussian resolution differences ($\Delta \sigma^2$) act via the 2nd derivative ($\partial^2 I / \partial E^2$, the 1D diffusion equation; Koenderink, 1984). Because derivatives are **linear**, $\mathcal{T}[a I_1 + b I_2] = a\mathcal{T}[I_1] + b\mathcal{T}[I_2]$, enabling transfer to unseen peak ratios. |
| **3. Take-Off Angle & Attenuation Law** | Photoelectrons exiting at polar angle $\theta$ from the surface normal travel slanted path $d / \cos\theta$ through an overlayer of thickness $d$ (Fadley, 1984). Dividing Tool B by Tool A cancels intrinsic substrate emission and yields the exponential optical-depth factor $\exp[-\tau(\sec\theta_B - \sec\theta_A)]$. |
| **4. `film_shortcut` vs. 1-Homogeneity** | Your `film_shortcut` branch $\gamma_{\text{out}} x$ in [layers.py](file:///d:/git/GGRD-SP/models/layers.py#L143) **is** 1-homogeneous in $x$, **but** the residual branch $+\,\Delta(x)$ still contains `Conv1d` biases, QC-frozen `SafeBatchNorm1d` statistics, and internal FiLM $+\,\beta$. Removing biases and BatchNorm from $\Delta(x)$ makes the *entire* model strictly scale-equivariant (Mohan et al., 2020). |
| **5. FiLM OOD Failure (`rel_int` & `flux`)** | `relative_intensity_single_region` cancels tool power and directly measures wafer stoichiometry; raw `total_flux_single_die` shifts when high-RSF (`Ti2p`: `7.91`) and low-RSF (`Si2p`: `0.817`) elements trade concentration (Scofield, 1976). ReLU MLPs trained on narrow QC scalars extrapolate linearly with arbitrary slopes out-of-distribution (Xu et al., 2021). |
| **6. Keeping `by_mean_intensity_single_die`** | **Your production choice to keep die-mean normalization (and avoid GP flux / per-region max normalization) is completely sound.** Mathematically, when the transfer model is **1-homogeneous**, the stoichiometry-dependent die-mean ratio $\kappa^{(w)}$ is identical across all regions of a die and **cancels out to zero error in Stage 12 Atomic Percentage**. |
| **7. Paired Scale Augmentation** | Both `x_source` and `y_target` are multiplied by the **same** $\alpha$: $(\alpha x, \alpha y)$. The tool ratio $y/x$ never changes, and the input amplitude $\alpha x$ itself carries the scale—so no metadata indicator is needed, while additive biases are penalized and eliminated. |
| **8. Receptive Field Paradox in Unified Models** | Large receptive fields help unified models for two real reasons: (a) non-local **Shirley inelastic backgrounds** span the full 10–18 eV window (Shirley, 1972), and (b) recognizing which element region is present when `use_energy_input_channels: false`. They fail on `PMG_E` only because *unconstrained* dense wide filters also learn cross-peak subtraction across `Ti-N` and `Ti-O` (~3.5 eV apart). |
| **9. Physical Transfer Model (`PhysTransfer1D`)** | A ~20-parameter, strictly 1-homogeneous 3-block layer (Energy Warp → Zero-Bias Unit-Sum Resolution Kernel → Smooth Transmission Gain + Cumulative Inelastic Tail) achieves full-region physical awareness without ever overfitting QC peak templates. |

---

## 1. Cause of "Subtracted Peak" Troughs (Clarified "Devoid of Intensity")

When the transformed `PMG_E` spectrum looks as if **a peak-shaped chunk was subtracted out of certain binding-energy spans** (staying positive rather than clipping to zero), **yes—the root cause is still learned additive/cross-peak modification from the QC training set**, acting through two specific mechanisms:

1. **Bipolar Shift / Gain Residuals Memorized Additively:**
   Suppose Tool B's spectrum on `PMG` (QC) is shifted by $\Delta E$ or has lower die-normalized height than Tool A in a given binding-energy span $E_-$. The QC difference wave $\Delta_{\text{QC}}(E) = \bar{I}_B^{\text{QC}}(E) - \bar{I}_A^{\text{QC}}(E)$ has a **negative peak-shaped lobe** ($\Delta_{\text{QC}}(E_-) < 0$).
   - An unconstrained residual network $\hat{I}_B(E) = I_A(E) + \Delta(I_A, \text{cond})$ ([resnet.py](file:///d:/git/GGRD-SP/models/resnet.py#L178-L217)) stores much of $\Delta_{\text{QC}}(E_-)$ in `Conv1d` biases, frozen `SafeBatchNorm1d` mean offsets ([layers.py](file:///d:/git/GGRD-SP/models/layers.py#L37-L64)), and FiLM $\beta$ offsets—especially because `get_l2_regularization()` ([resnet.py](file:///d:/git/GGRD-SP/models/resnet.py#L219-L230)) penalizes `Conv1d` weights while **leaving biases and BatchNorm unpenalized**.
   - When `PMG_E` enters with a different peak height or shifted `Ti-O : Ti-N` balance (and even worse, if an out-of-distribution FiLM scalar amplifies $\gamma$ or $\beta$), the network literally subtracts that memorized negative lobe $-|\Delta_{\text{QC}}(E_-)|$ from $I_A^{\text{EXP}}(E)$, carving a visible trough or "bite" out of the peak.
2. **Destructive Cross-Sub-Peak Weights Across Neighboring Peaks (~2.5–3.5 eV):**
   In `PMG`, `Ti-N` (~455 eV) and `Ti-O` (~458.5 eV)—or `Ti-O` (~530 eV) and `Si-O` (~532.8 eV) in `O1s`—have a nearly constant amplitude ratio. A filter wide enough to touch both peaks simultaneously can place a **negative weight** at distance $\delta E \approx 3.5\text{ eV}$, using one peak's height to subtract residual intensity at the neighboring peak's position. When `PMG_E` boosts `Ti-O` or `Si-O` by $2\times\text{–}3\times$, that negative cross-weight subtracts $2\times\text{–}3\times$ too much intensity from the adjacent span.

---

## 2. Why Energy Shift and Broadening Act Locally—and How They Connect to Superposition

Consider the two primary shape transformations between two XPS spectrometers:

### A. Binding-Energy Calibration Shift ($\Delta E$) Is a Local 1st-Derivative Operator
Suppose Tool B has a small energy-scale offset $\Delta E$ relative to Tool A (typically $0.05\text{–}0.30\text{ eV}$, much smaller than a core-level peak FWHM of $0.9\text{–}1.6\text{ eV}$):
$$I_B(E) = I_A(E + \Delta E)$$
Expanding $I_A(E + \Delta E)$ in a Taylor series around $E$:
$$I_A(E + \Delta E) = I_A(E) + \Delta E \frac{\partial I_A(E)}{\partial E} + \frac{(\Delta E)^2}{2}\frac{\partial^2 I_A(E)}{\partial E^2} + \mathcal{O}(\Delta E^3)$$
On a discrete grid with step $h$ (e.g., $0.1\text{ eV}$), $\frac{\partial I_A}{\partial E}$ at point $n$ depends **only on its immediate neighbors** $n-1$ and $n+1$ via the 3-point kernel $[-\frac{1}{2h},\; 0,\; +\frac{1}{2h}]$. Shifting a curve at $455.0\text{ eV}$ requires zero information from $458.5\text{ eV}$.

### B. Instrumental Resolution Difference ($\Delta\sigma^2$) Is a Local 2nd-Derivative Operator
An XPS spectrometer's instrumental energy resolution (X-ray monochromator + hemispherical analyzer pass energy and slit width) convolves the intrinsic spectrum with an approximately Gaussian apparatus profile $G_\sigma(E) = \frac{1}{\sqrt{2\pi}\sigma}\exp(-E^2 / 2\sigma^2)$. Because the convolution of two Gaussians adds their variances ($\sigma_B^2 = \sigma_A^2 + \Delta\sigma^2$), broadening Tool A's spectrum to Tool B's resolution means convolving $I_A$ with $G_{\sqrt{\Delta\sigma^2}}$.

A foundational theorem of scale-space physics (**Koenderink, 1984**) states that Gaussian convolution is the exact Green's function of the **1D diffusion (heat) partial differential equation**, $\frac{\partial I}{\partial (\sigma^2)} = \frac{1}{2}\frac{\partial^2 I}{\partial E^2}$. For small differential broadening $\Delta\sigma^2$:
$$\big(G_{\sqrt{\Delta\sigma^2}} * I_A\big)(E) = I_A(E) + \frac{1}{2}\Delta\sigma^2 \frac{\partial^2 I_A(E)}{\partial E^2} + \mathcal{O}\big((\Delta\sigma^2)^2\big)$$
*(Similarly, first-order regularized sharpening for $\Delta\sigma^2 < 0$ subtracts $\frac{1}{2}|\Delta\sigma^2|\frac{\partial^2 I_A}{\partial E^2}$.)* On a discrete grid, $\frac{\partial^2 I_A}{\partial E^2}$ is the local 3-point curvature kernel $[\frac{1}{h^2},\; -\frac{2}{h^2},\; \frac{1}{h^2}]$.

### C. Connection to Superposition and Zero-Shot `PMG_E` Generalization
Combining multiplicative transmission gain $G(E)$, shift $\Delta E$, and resolution change $\Delta\sigma^2$ yields the local differential operator:
$$\mathcal{T}[I](E) \approx G(E)\!\left[I(E) + \Delta E\,\frac{\partial I(E)}{\partial E} + \frac{(\Delta E)^2 + \Delta\sigma^2}{2}\,\frac{\partial^2 I(E)}{\partial E^2}\right]$$
Because scalar multiplication and differentiation ($\frac{\partial}{\partial E}, \frac{\partial^2}{\partial E^2}$) are **linear operators**, $\mathcal{T}$ strictly obeys the **Principle of Superposition**:
$$\mathcal{T}\big[a\,I_{\text{Ti-N}}(E) + b\,I_{\text{Ti-O}}(E)\big] = a\,\mathcal{T}\big[I_{\text{Ti-N}}\big](E) + b\,\mathcal{T}\big[I_{\text{Ti-O}}\big](E)$$
Therefore, if a model is constrained to represent this linear local operator, learning $(G, \Delta E, \Delta\sigma^2)$ from **one** fixed QC mixture $(a_{\text{QC}}, b_{\text{QC}})$ mathematically guarantees exact transfer for **any** unseen `PMG_E` mixture $(a_{\text{EXP}}, b_{\text{EXP}})$—and even for chemically shifted peaks at new positions.

---

## 3. Meaning of Take-Off Angle & Step-by-Step Derivation of the Substrate Ratio Law

### A. Physical Meaning of Take-Off Angle (and Important Vendor Convention Note)
When X-rays penetrate a wafer, core-level photoelectrons are generated at vertical depth $z$ below the top surface. Only photoelectrons travelling along the collection axis of the electron energy analyzer's input lens enter the detector (**Fadley, 1984**).

```
      Surface Normal (z = 0)
            |      /  Analyzer Collection Axis (Tool k)
            | θ_k /
            |    /
            |   /  α_k (surface grazing angle = 90° - θ_k)
  ==========+====================  Top surface (z = 0)
  TiN/TiON  |  / L_k = d / cos(θ_k)
  film (d)  | /
  ----------+--------------------  Film / SiO2 interface (z = d)
   Buried   *  <-- Photoelectron excited in SiO2 substrate
    SiO2
```

> [!WARNING]
> **Two Angle Conventions in XPS Literature:** Surface-science physics papers and NIST databases define **emission angle $\theta$ from the surface normal** (so perpendicular collection is $\theta = 0^\circ$, path length $= d / \cos\theta$). Many commercial XPS vendor manuals define **take-off angle $\alpha = 90^\circ - \theta$ from the wafer surface plane** (so perpendicular collection is $\alpha = 90^\circ$, path length $= d / \sin\alpha$). The equations in this report use $\theta$ measured from the **surface normal** ($\cos\theta = \sin\alpha$). Even when two tool models share the same central axis $\theta$, different input-lens **acceptance solid-angle cones** (e.g., $\pm 8^\circ$ vs. $\pm 30^\circ$) yield different effective averages $\langle \cos\theta \rangle$.

### B. Step-by-Step Derivation of the Cross-Tool Buried Substrate Ratio
Consider photoelectrons of binding energy $E$ (such as the `Si-O` component of `O1s` at ~532.8 eV or `Si2p` at ~103.3 eV) emitted from the buried `SiO2` substrate beneath a uniform `TiN`/`TiON` film of thickness $d$:

1. **Unattenuated Intensity Leaving the `SiO2` Interface ($z = d$):**
   Integrating emission over all depths $z \in [d, \infty)$ inside the semi-infinite `SiO2` substrate on Tool $k \in \{A, B\}$ yields an interface signal proportional to Tool $k$'s X-ray flux $\Phi_k$, spectrometer Intensity–Energy Response Function & geometric collection factor $T_k(E)$ (**Seah & Anthony, 1984**), and the specimen's intrinsic bulk `SiO2` emissivity $I_{\text{sub}}^{\infty}(E)$ (**Fadley, 1984**):
   $$I_{\text{sub}, k}^{\text{interface}}(E) = \Phi_k \, T_k(E) \, I_{\text{sub}}^{\infty}(E)$$
   *(Note: Any fixed geometric $\cos\theta_k$ projection factor of the analyzer slit vs. X-ray spot depends only on Tool $k$'s fixed hardware geometry and is absorbed directly into $T_k(E)$.)*

2. **Beer–Lambert Exponential Attenuation Across the Overlayer ($0 \le z \le d$):**
   To reach vacuum at angle $\theta_k$ from the surface normal, an electron leaving $z = d$ travels slanted distance $L_k = d / \cos\theta_k$ through the `TiN`/`TiON` film. Inelastic scattering removes electrons from the elastic no-loss peak exponentially with the film's inelastic mean free path $\lambda_{\text{film}}(E, \rho)$ (**Fadley, 1984**):
   $$I_{\text{sub}, k}(E) = \Phi_k \, T_k(E) \, I_{\text{sub}}^{\infty}(E) \cdot \exp\!\left(-\frac{d}{\lambda_{\text{film}}(E, \rho)\,\cos\theta_k}\right)$$

3. **Collapse Thickness $d$ and Temperature-Dependent Density $\rho$ into Optical Depth $\tau$:**
   Define the specimen's dimensionless optical depth $\tau \equiv \frac{d}{\lambda_{\text{film}}(E, \rho)}$ (since higher film density $\rho$ shortens $\lambda_{\text{film}} \propto 1/\rho$, both thickness and deposition-temperature density enter purely through $\tau$):
   $$I_{\text{sub}, k}(E) = \Phi_k \, T_k(E) \, I_{\text{sub}}^{\infty}(E) \cdot \exp\!\left(-\frac{\tau}{\cos\theta_k}\right)$$

4. **Take the Ratio Between Tool B and Tool A on the Same Paired Wafer:**
   Because the paired measurements inspect the **same specimen**, $I_{\text{sub}}^{\infty}(E)$ and $\tau$ are identical in numerator and denominator. Absorbing flux-normalized tool transmission into $\tilde{T}_k(E)$ and cancelling $I_{\text{sub}}^{\infty}(E)$:
   $$\frac{I_{\text{sub}, B}(E)}{I_{\text{sub}, A}(E)} = \frac{\tilde{T}_B(E)\,\cancel{I_{\text{sub}}^{\infty}(E)}\,\exp(-\tau / \cos\theta_B)}{\tilde{T}_A(E)\,\cancel{I_{\text{sub}}^{\infty}(E)}\,\exp(-\tau / \cos\theta_A)} = \frac{\tilde{T}_B(E)}{\tilde{T}_A(E)} \cdot \exp\!\left[-\tau\!\left(\frac{1}{\cos\theta_B} - \frac{1}{\cos\theta_A}\right)\right]$$
   - If $\theta_A = \theta_B$ (identical effective geometry), the exponent vanishes ($\exp(0) = 1$) and the cross-tool ratio $\tilde{T}_B(E)/\tilde{T}_A(E)$ is **100% independent of film thickness $d$ and density $\rho$**.
   - If $\theta_A \neq \theta_B$, the cross-tool ratio genuinely varies with $\tau$ across `0.3–6 nm`.

---

## 4. Does Scaling-Only FiLM at the Shortcut (`film_shortcut: true`) Give 1-Homogeneity?

Your intuition behind adding `film_shortcut: true` in [layers.py](file:///d:/git/GGRD-SP/models/layers.py#L90-L144) is **spot-on for the shortcut branch itself**, because `_apply_shortcut` computes:
$$y = \underbrace{\gamma_{\text{out}}(\text{cond}) \cdot x}_{\text{Shortcut branch}} + \underbrace{\Delta(x, \text{cond})}_{\text{Residual CNN branch}}$$

If $\text{cond}$ contains only hardware/energy metadata (not wafer composition), the shortcut term $\gamma_{\text{out}}(\text{cond}) \cdot x$ **is strictly 1-homogeneous**: scaling peak $x$ by $c > 0$ scales $\gamma_{\text{out}} \cdot (c x) = c (\gamma_{\text{out}} x)$ cleanly.

**However, `film_shortcut: true` alone does NOT make the full prediction $y$ 1-homogeneous**, because the second term $+\,\Delta(x, \text{cond})$ still violates scale equivariance in three places in [resnet.py](file:///d:/git/GGRD-SP/models/resnet.py#L181-L189):
1. **`Conv1d` additive biases (`bias=True`):** Even when $x \to 0$, $\Delta(0) \neq 0$.
2. **`SafeBatchNorm1d` (`use_batch_norm: true`):** During inference, BatchNorm computes $\gamma_{\text{BN}} \frac{z - \mu_{\text{QC}}}{\sqrt{\sigma_{\text{QC}}^2 + \epsilon}} + \beta_{\text{BN}}$ (**Ioffe & Szegedy, 2015**), subtracting a constant nonzero mean $\mu_{\text{QC}}$ frozen to `PMG` and dividing by `PMG`'s tiny activation variance $\sigma_{\text{QC}}^2$.
3. **Internal FiLM shift $+\,\beta$:** When `film_internal_layers: true`, internal layers add nonzero $\beta(\text{cond})$.

As proven by **Mohan et al. (2020)** for Bias-Free CNNs (BF-CNNs), a ReLU convolutional network satisfies exact 1-homogeneity $f(c \cdot x) = c \cdot f(x)$ for all $c > 0$ **if and only if every additive constant (Conv bias, BatchNorm mean/bias, and FiLM $\beta$) is zero**, because $\text{ReLU}(c \cdot z) = c \cdot \text{ReLU}(z)$ for $c > 0$, whereas $\text{ReLU}(c \cdot z + b) \neq c \cdot \text{ReLU}(z + b)$. Pairing your `film_shortcut: true` with a **bias-free, BatchNorm-free $\Delta(x)$** completes the exact scale symmetry you intended.

---

## 5. Why Composition-Coupled FiLM Scalars Are Harmful Out-of-Distribution

### A. What "Direct Proxy for Atomic Concentration" Means (`relative_intensity_single_region`)
In [flux_and_intensity.py](file:///d:/git/GGRD-SP/utility/flux_and_intensity.py#L160-L177), GGRD-SP defines:
$$\text{relative\_intensity\_single\_region}_r = \frac{\bar{I}_{r,\text{die}}}{\frac{1}{N_{\text{reg}}}\sum_{j=1}^{N_{\text{reg}}} \bar{I}_{j,\text{die}}}$$
Suppose X-ray tube intensity drops by 40% before maintenance, or leaps up by 50% after maintenance: every region $j$ on that die drops or leaps by the exact same factor, so **all tool intensity drift cancels out of numerator and denominator**. What remains is purely **how strong element $r$'s peak is relative to the other elements on that wafer**—which is monotonic with element $r$'s atomic concentration. Conditioning FiLM on this scalar means conditioning the tool model directly on **wafer stoichiometry**.

### B. Why RSF Differences Make Raw `total_flux_single_die_standardized` Bad Across `PMG` → `PMG_E`
Photoionization cross-sections (**Scofield, 1976**; `quantification.rsf_table` in [config.yaml](file:///d:/git/GGRD-SP/config/config.yaml#L82-L90)) vary by nearly $10\times$ across your elements: `Ti2p = 7.91`, `O1s = 2.93`, `N1s = 1.80`, `Si2p = 0.817`. Integrated die flux is approximately:
$$\text{total\_flux\_single\_die} \propto \Phi_{\text{tool}}(t) \sum_{r} C_r \cdot \text{RSF}_r$$
Suppose Tool A has **zero hardware drift** ($\Phi_{\text{tool}}(t) = \text{const}$), and you measure a `6 nm` `PMG` wafer (rich in `Ti2p`, `RSF = 7.91`) followed immediately by a `0.3 nm` `PMG_E` wafer (`Ti2p` largely replaced by `O1s` at `2.93` and `Si2p` at `0.817`). Even though X-ray power did not change at all, $\sum C_r \text{RSF}_r$ drops sharply—pushing `total_flux_single_die_standardized` several standard deviations negative. FiLM **hallucinates that the X-ray source degraded severely** and applies a false drift modulation to `PMG_E`.

### C. Why the FiLM ReLU MLP Generates Wild $\gamma, \beta$ Values on `PMG_E`
In [film.py](file:///d:/git/GGRD-SP/models/film.py#L418-L429), `FiLMGenerator` passes conditioning features through a 2-layer ReLU MLP (**Perez et al., 2018**). Let $u$ denote `relative_intensity_single_region` for `Ti2p`:
- During training on `PMG` (QC), $u$ sits inside a razor-thin interval, e.g., $u \in [1.28, 1.32]$, where the true tool gain is roughly constant ($\gamma \approx 1.10$).
- Inside $[1.28, 1.32]$, a ReLU MLP can fit noisy QC targets with a steep local hyperplane slope, e.g., $\gamma(u) \approx 3.66 - 2.0\,u$ (giving $1.10$ at $u = 1.28$ and $1.02$ at $u = 1.32$—negligible training error).
- **Theoretical Extrapolation Theorem (Xu et al., 2021):** Outside the convex hull of its training data, a ReLU MLP converges rapidly to a **piecewise-linear ray** extending indefinitely with whatever boundary slope happened to form at the edge of the training cluster.
- When a `0.3 nm` `PMG_E` wafer enters with $u = 0.25$, that ray extrapolates to $\gamma(0.25) = 3.66 - 2.0(0.25) = \mathbf{3.16}$ ($3\times$ phantom amplification); on `O1s` where $u$ surges to $2.40$, $\gamma(2.40) = 3.66 - 2.0(2.40) = \mathbf{-1.14}$ (sign inversion / subtracted trough).

---

## 6. Keeping `by_mean_intensity_single_die`: Why Your Production Choice Works for Atomic-%!

> [!IMPORTANT]
> **Your engineering decision to keep `by_mean_intensity_single_die`—and to reject both GP-predicted flux (which cannot foresee unscheduled maintenance jumps) and per-region max normalization (which destroys inter-element peak ratios)—is completely valid.** In fact, once the transfer model is **1-homogeneous**, keeping `by_mean_intensity_single_die` introduces **zero stoichiometry bias into Stage 12 Atomic Percentage**.

Here is the exact algebraic proof:

1. **Maintenance Drift Cancels Exactly:**
   Let raw regional intensities on wafer $w$ at time $t$ be $I_{A,r}^{\text{raw}}(E) = \Phi_A(t)\,S_{A,r}^{(w)}(E)$ and $I_{B,r}^{\text{raw}}(E) = \Phi_B(t)\,g_r\,\tilde{\mathcal{T}}_r[S_{A,r}^{(w)}](E)$, where $\Phi_A(t), \Phi_B(t)$ are arbitrary, unscheduled post-maintenance tool intensity levels, $g_r = T_B(E_r)/T_A(E_r)$ is the true regional transmission ratio, and $\tilde{\mathcal{T}}_r$ is the unit-area shape/shift operator. Dividing by each tool's die mean intensity $\bar{I}_{k,\text{die}} = \Phi_k(t)\,\bar{S}_{k,\text{die}}^{(w)}$ eliminates $\Phi_A(t)$ and $\Phi_B(t)$ identically:
   $$x_{A,r}^{(w)}(E) = \frac{S_{A,r}^{(w)}(E)}{\bar{S}_{A,\text{die}}^{(w)}}, \qquad y_{B,r}^{(w)}(E) = \underbrace{\left(\frac{\bar{S}_{A,\text{die}}^{(w)}}{\bar{S}_{B,\text{die}}^{(w)}}\right)}_{C_{\text{die}}^{(w)}} g_r\,\tilde{\mathcal{T}}_r\!\left[x_{A,r}^{(w)}\right]\!(E)$$

2. **What a 1-Homogeneous Model Learns on `PMG` (QC) and Predicts on `PMG_E`:**
   On `PMG`, every wafer has QC stoichiometry, so $C_{\text{die}}^{(\text{QC})}$ is a constant. A 1-homogeneous model trained on `PMG` learns the exact operator $f_r(x) = C_{\text{die}}^{(\text{QC})}\,g_r\,\tilde{\mathcal{T}}_r[x]$.
   When evaluated on an unseen `PMG_E` wafer (where the true normalized target has prefactor $C_{\text{die}}^{(\text{EXP})} \neq C_{\text{die}}^{(\text{QC})}$), 1-homogeneity gives:
   $$\hat{y}_{B,r}^{(\text{EXP})}(E) = \underbrace{\left(\frac{C_{\text{die}}^{(\text{QC})}}{C_{\text{die}}^{(\text{EXP})}}\right)}_{\kappa^{(w)}} \cdot y_{B,r}^{(\text{EXP})}(E)$$

3. **Exact Cancellation in Stage 12 Atomic Percentage ([quantification.py](file:///d:/git/GGRD-SP/utility/quantification.py)):**
   Crucially, $\kappa^{(w)}$ is a **single scalar per die**—it has **no region subscript $r$**. Because iterative Shirley background subtraction (Shirley, 1972) and trapezoidal integration are linear/1-homogeneous ($\text{Area}(\kappa\,y) = \kappa\,\text{Area}(y)$), every region's net peak area on that die is multiplied by the exact same $\kappa^{(w)}$:
   $$\widehat{\text{At.\%}}_r = \frac{\big(\kappa^{(w)} A_r^{\text{true}}\big) / \text{RSF}_r}{\sum_{j=1}^{N_{\text{reg}}} \big(\kappa^{(w)} A_j^{\text{true}}\big) / \text{RSF}_j} = \frac{\cancel{\kappa^{(w)}} \big(A_r^{\text{true}} / \text{RSF}_r\big)}{\cancel{\kappa^{(w)}} \sum_{j=1}^{N_{\text{reg}}} \big(A_j^{\text{true}} / \text{RSF}_j\big)} = \text{At.\%}_r^{\text{true}}$$
   *Bonus for Stage 11 visual overlays:* Because any die normalized by `by_mean_intensity_single_die` has a mean intensity across all regions on that die identically equal to `1.0`, simply dividing each predicted die's spectra by that predicted die's own mean ($\hat{y}_{B,r} \leftarrow \hat{y}_{B,r} / \bar{\hat{y}}_{B,\text{die}}$) removes $\kappa^{(w)}$ from the Stage 11 spectrum plots and RMSE metrics as well!

---

## 7. Why Paired Scale Augmentation Does Not Confuse the Model

Your concern would be 100% valid if we scaled only the target (changing $y/x$ randomly with no feature to predict $\alpha$). Instead, **Scale-Equivariant Paired Augmentation** multiplies **both the source input and the target label by the exact same random scalar $\alpha > 0$**:
$$\big(x_{\text{aug}},\, y_{\text{aug}}\big) = \big(\alpha \cdot x_{\text{source}},\, \alpha \cdot y_{\text{target}}\big), \qquad \alpha \sim \text{Uniform}(0.2,\, 2.5)$$

Why is there zero confusion and no extra indicator needed? **Because the amplitude of the input spectrum $x_{\text{aug}}$ itself tells the model $\alpha$, while the cross-tool mapping ratio $y_{\text{aug}} / x_{\text{aug}} = y_{\text{target}} / x_{\text{source}}$ never changes:**

- Suppose at binding energy $E$, the true tool transformation is $y = 1.2\,x$.
- **Without augmentation on `PMG`:** Every training point sits near $(x = 1.00,\; y = 1.20)$. Both $f_{\text{good}}(x) = 1.2\,x$ and $f_{\text{bad}}(x) = x + 0.20$ achieve zero training loss.
- **With paired augmentation $(\alpha x, \alpha y)$:** Training pairs become $(0.20 \mapsto 0.24)$, $(1.00 \mapsto 1.20)$, and $(2.50 \mapsto 3.00)$. Every pair lies on the **exact same deterministic line $y = 1.2\,x$**—no hidden variable is required! Meanwhile, $f_{\text{bad}}(x) = x + 0.20$ predicts $0.40$ and $2.70$, incurring large MSE penalties that force gradient descent to drive all additive biases to zero.
- *(Note: If you enforce a strictly bias-free, BatchNorm-free architecture as in Section 4, $f(\alpha x) = \alpha f(x)$ holds analytically for all $\alpha > 0$ even without augmentation; paired augmentation is most valuable when any biases remain in the network.)*

---

## 8. Receptive Field Paradox: Why Wide Receptive Fields Help Your Unified Model Yet Hurt `PMG_E`

Your empirical finding on production data—that **larger receptive fields improve atomic-% accuracy in the unified model**—is completely real and arises from **two legitimate long-range physical requirements**:

1. **Shirley Inelastic Scattering Backgrounds Are Non-Local Across the Entire Region (10–18 eV):**
   In XPS, electrons losing energy to inelastic collisions create a step background at higher binding energies proportional to the **cumulative peak integral** $\int_{E_{\min}}^{E} I(E')\,dE'$ (**Shirley, 1972**). Stage 12 atomic-% quantification ([quantification.py](file:///d:/git/GGRD-SP/utility/quantification.py)) fits iterative Shirley backgrounds anchored to the region's left and right endpoints. If Tool A and Tool B differ in inelastic background step ratio, predicting the right high-BE endpoint baseline requires integrating across the **entire 10–18 eV regional window**—which a tiny 1.5 eV kernel cannot see.
2. **Implicit Region Recognition When `unified_model: true` and `use_energy_input_channels: false`:**
   In [config.yaml](file:///d:/git/GGRD-SP/config/config.yaml#L36-L37), a single unified CNN transforms `Ti2p` (~458 eV), `O1s` (~531 eV), `N1s` (~398 eV), and `Si2p` (~102 eV) without explicit binding-energy channels (and with `use_film: false` in [resnet.yaml](file:///d:/git/GGRD-SP/config/resnet.yaml#L12)). Because the spectrometer transmission ratio $T_B(E)/T_A(E)$ varies with kinetic/binding energy (**Seah & Anthony, 1984**), a tiny local kernel cannot tell *which orbital region* it is looking at! A wide receptive field recognizes the full spin-orbit doublet silhouette (e.g., `Ti2p`'s ~5.7 eV doublet spacing) to identify the region and apply the right regional gain, while also averaging down counting noise.

**Why that same wide receptive field fails on `PMG_E`:**
An *unconstrained* wide `Conv1d` / `UNet` / `ASPP` uses hundreds of free high-frequency weights across 5–18 eV lags. Beyond learning the smooth cumulative background and region identity, it **overfits the fixed QC correlation between neighboring chemical sub-peaks** (`Ti-N` at 455 eV vs. `Ti-O` at 458.5 eV; `Ti-O` at 530 eV vs. `Si-O` at 532.8 eV).

> [!TIP]
> **How to Keep Unified Atomic-% Accuracy While Eliminating Cross-Peak Overfitting:**
> Decouple **peak-shape adjustment** from **long-range energy/background context**:
> 1. Pass explicit binding energy `E` (`use_energy_input_channels: true` or smooth $G(E)$) so the unified model knows the exact orbital energy without guessing from QC peak silhouettes.
> 2. Use a **narrow (< 1.5–2.0 eV), bias-free kernel** for peak shift & resolution, paired with a **1-parameter cumulative integral (or heavily low-pass smoothed) branch** for the 10–18 eV inelastic background step.

---

## 9. Example Low-Parameter Physical Transfer Layer (`PhysTransfer1D`)

Below is a compact, end-to-end differentiable PyTorch architecture (~20–40 parameters total for a unified model!) that encodes exact spectrometer physics and satisfies strict 1-homogeneity $\mathcal{T}(c \cdot I_A) = c \cdot \mathcal{T}(I_A)$:

```mermaid
flowchart TD
    subgraph Inputs["Inputs per Region"]
        IA["Source Intensity I_A(E) — shape (B, 1, L)"]
        EB["Binding Energy Grid E — shape (B, 1, L)"]
        CD["Hardware Metadata (die_one_hot, tool)"]
    end

    subgraph B1["Block 1: Energy Calibration Warp (~11 params)"]
        DE["Smooth Offset: dE(E, die) = a_0 + a_1*(E/1000) + d_die"]
        W1["1D Differentiable Interp: I_1(E) = Interp(I_A, E + dE)"]
    end

    subgraph B2["Block 2: Differential Resolution (6 free params)"]
        K2["Zero-Bias Unit-Sum Conv1d (k=7, ~1.2 eV, sum(K)=1, bias=False)"]
    end

    subgraph B3["Block 3: IERF Transmission and Inelastic Step (~8-14 params)"]
        CS["Cumulative Inelastic Tail: dk_S * CumTrapz(I_2, E)"]
        GE["Smooth Gain Curve: G(E, die) = softplus(Poly(E/1000, die))"]
        MUL["Multiply: G(E, die) * (I_2 + Tail)"]
    end

    OUT["Predicted Target I_B_hat(E) (Optional: Die-Mean = 1 Renorm)"]

    EB --> DE
    CD --> DE
    IA --> W1
    DE --> W1
    W1 -->|"I_1(E)"| K2
    K2 -->|"I_2(E)"| CS
    K2 -->|"I_2(E)"| MUL
    EB --> CS
    CS --> MUL
    EB --> GE
    CD --> GE
    GE --> MUL
    MUL --> OUT
```

### Purpose and Equation of Each Block
1. **Block 1 — Energy Calibration Warp ($\Delta E$):**
   Corrects spectrometer work-function and voltage-divider energy offsets ($\Delta E(E) = a_0 + a_1 \tilde{E} + d_{\text{die}}$, where $\tilde{E} = E / 1000\text{ eV}$) via 1D linear grid interpolation $I_1(E) = \text{Interp1D}(I_A, E + \Delta E(E))$. Strictly linear in $I_A$.
2. **Block 2 — Zero-Bias Unit-Sum Resolution Kernel ($K$):**
   Matches pass-energy / monochromator FWHM broadening or sharpening using a narrow `kernel_size = 7` (~1.2 eV) `Conv1d(..., bias=False)` with reflection padding and weights parameterized as $K = \delta_{\text{center}} + (w - \bar{w})$ so $\sum_m K_m = 1$. Preserves integrated peak area and cannot couple sub-peaks 3.5 eV apart.
3. **Block 3 — Smooth Transmission Ratio $G(E)$ & Cumulative Inelastic Step ($\Delta k_S$):**
   Models the long-range 10–18 eV difference in inelastic scattering background (**Shirley, 1972**) with a single parameter $\Delta k_S$ multiplying the cumulative trapezoidal integral $\int_{E_{\min}}^{E} I_2(E')\,dE'$, then multiplies by a smooth polynomial/spline Intensity–Energy Response Function ratio $G(E, \text{die}) > 0$ (**Seah & Anthony, 1984**):
   $$\hat{I}_B(E) = G(E, \text{die}) \cdot \left(I_2(E) + \Delta k_S \int_{E_{\min}}^{E} I_2(E')\,dE'\right)$$

Because $G(E, \text{die})$ and $\Delta E(E, \text{die})$ depend **only on binding energy $E$ and die/tool hardware**—never on $I_A$—every block is strictly linear in $I_A$. Phantom peaks and subtracted-peak troughs are structurally impossible, yet full-window Shirley background behavior and cross-energy unified gain $G(E)$ are captured explicitly.

---

## 10. Verified References

1. **Fadley, C. S. (1984).** *Angle-resolved x-ray photoelectron spectroscopy.* Progress in Surface Science, 16(3), 275–388. (Overlayer/substrate Beer–Lambert attenuation $e^{-d / (\lambda\cos\theta)}$ and analyzer geometry.)
2. **Ioffe, S., & Szegedy, C. (2015).** *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.* Proceedings of the 32nd International Conference on Machine Learning (ICML), PMLR 37, 448–456. (Frozen inference-time population mean/variance mechanics.)
3. **Koenderink, J. J. (1984).** *The structure of images.* Biological Cybernetics, 50(5), 363–370. (Equivalence between Gaussian resolution broadening and the local 2nd-derivative diffusion equation $\partial I / \partial t = \frac{1}{2}\partial^2 I / \partial E^2$.)
4. **Mohan, S., Kadkhodaie, Z., Simoncelli, E. P., & Fernandez-Granda, C. (2020).** *Robust and Interpretable Blind Image Denoising via Bias-Free Convolutional Neural Networks.* International Conference on Learning Representations (ICLR 2020). (Proof that removing Conv and BatchNorm additive biases makes ReLU CNNs 1-homogeneous $f(cx) = cf(x)$ and enables out-of-distribution scale generalization.)
5. **Perez, E., Strub, F., de Vries, H., Dumoulin, V., & Courville, A. (2018).** *FiLM: Visual Reasoning with a General Conditioning Layer.* Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-18), 32(1), 3942–3951. (Feature-wise affine modulation $\gamma(c) h + \beta(c)$.)
6. **Scofield, J. H. (1976).** *Hartree-Slater subshell photoionization cross-sections at 1254 and 1487 eV.* Journal of Electron Spectroscopy and Related Phenomena, 8(2), 129–137. DOI: `10.1016/0368-2048(76)80015-1`. (Theoretical Al $K\alpha$ photoionization cross-sections / RSFs underlying stoichiometry-induced total die flux shifts.)
7. **Seah, M. P., & Anthony, M. T. (1984).** *Quantitative XPS: The calibration of spectrometer intensity–energy response functions. 1—The establishment of reference procedures and instrument behaviour.* Surface and Interface Analysis, 6(5), 230–241. (Spectrometer Intensity–Energy Response Function $T(E)$ governing cross-instrument transmission ratios.)
8. **Shirley, D. A. (1972).** *High-Resolution X-Ray Photoemission Spectrum of the Valence Bands of Gold.* Physical Review B, 5(12), 4709–4714. (Non-local cumulative integral inelastic scattering background across core-level and valence windows.)
9. **Xu, K., Zhang, M., Li, J., Du, S. S., Kawarabayashi, K., & Jegelka, S. (2021).** *How Neural Networks Extrapolate: From Feedforward to Graph Neural Networks.* International Conference on Learning Representations (ICLR 2021, Oral). (Theoretical proof that ReLU MLPs extrapolate linearly along boundary hyperplanes outside narrow training support.)

---

## 11. Empirical `ResNet1D` Ablation Benchmark & Practical Workflow Without Take-Off Angle Specs

### A. Controlled `ResNet1D` Ablation (`PMG` → `PMG_E`)

To test the 1-homogeneity hypothesis directly on GGRD-SP's existing `ResNet1D` (`unified_model: true`, `by_mean_intensity_single_die`, 80 epochs, seed 42), a controlled benchmark was run on two synthetic `K4 → J5` (`-0.9 eV` shift + 30% energy-dependent transmission tilt) scenarios:
- **Scenario 1 (Mild `PMG_E`):** Default [data_generation.yaml](file:///d:/git/GGRD-SP/config/data_generation.yaml) (~3–5 at.% shift).
- **Scenario 2 (Extreme `PMG_E`):** Ultra-thin oxidized stress test (`Ti2p/N1s` weak, `O1s/Si2p` strong, flipped `Ti-O : Ti-N` ratio; ~15–20 at.% shift).

#### Scenario 1 — Mild `PMG_E` (~3–5 at.% shift)

| Variant | Homog. Err | Train Peak% | Test Peak% | Test Cheb% | Base At.% MAE | Test At.% MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. Baseline** (`BN`, `bias=True`, `CompFiLM`, `k=9`) | `1.83e+00` | 1.46 | 3.48 | 7.83 | 1.862 | 0.638 |
| **B. `film_shortcut` only** (`NoBN`, `NoComp`, `bias=True`, `k=9`) | `1.59e+00` | 1.32 | 3.77 | 9.25 | 1.862 | **0.385** |
| **C. Strict 1-Homog** (`NoBN`, `bias=False`, `film_shortcut`, `k=9`) | **`2.38e-06`** | 2.20 | **2.83** | 9.42 | 1.862 | 0.755 |
| **D. Strict 1-Homog + Die-Mean=1 Renorm** (`k=9`) | **`2.38e-06`** | 2.28 | 3.10 | 9.21 | 1.862 | 0.755 |
| **E. Strict 1-Homog + Die-Mean=1 Renorm** (`k=5`) | **`3.34e-06`** | 6.72 | 10.12 | 21.59 | 1.862 | 1.685 |

#### Scenario 2 — Extreme `PMG_E` (~15–20 at.% shift)

| Variant | Homog. Err | Train Peak% | Test Peak% | Test Cheb% | Base At.% MAE | Test At.% MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. Baseline** (`BN`, `bias=True`, `CompFiLM`, `k=9`) | `1.83e+00` | 1.46 | 11.27 | 19.13 | 3.169 | 2.466 |
| **B. `film_shortcut` only** (`NoBN`, `NoComp`, `bias=True`, `k=9`) | `1.59e+00` | 1.32 | 17.02 | 24.67 | 3.169 | 5.435 |
| **C. Strict 1-Homog** (`NoBN`, `bias=False`, `film_shortcut`, `k=9`) | **`2.38e-06`** | 2.20 | 6.28 | **13.04** | 3.169 | **1.590** |
| **D. Strict 1-Homog + Die-Mean=1 Renorm** (`k=9`) | **`2.38e-06`** | 2.28 | **4.93** | 13.49 | 3.169 | **1.590** |
| **E. Strict 1-Homog + Die-Mean=1 Renorm** (`k=5`) | **`3.34e-06`** | 6.72 | 13.07 | 23.89 | 3.169 | 2.949 |

#### Per-Element Test Atomic-% MAE on Extreme `PMG_E` (Scenario 2)

| Variant | `Ti2p` | `N1s` | `O1s` | `Cl2p` | `Si2p` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Untransformed Source (Base) | 0.589 | 0.506 | 6.781 | 0.113 | 7.856 |
| A. Baseline (`BN` + `bias` + `CompFiLM`) | 0.946 | 1.365 | 3.757 | 0.096 | 6.165 |
| B. `film_shortcut` (`NoBN`, `NoComp`, `bias=True`) | 1.878 | 1.243 | 10.273 | 0.194 | 13.585 |
| **C / D. Strict 1-Homog (`bias=False`, `k=9`)** | 1.306 | **0.635** | **2.528** | 0.101 | **3.378** |

#### Key Findings
1. **Removing `Conv1d` biases prevents extreme OOD collapse:** `film_shortcut` + `NoBN` + `NoCompFiLM` with `bias=True` (Variant B) collapsed on extreme `PMG_E` (`5.435%` At.% MAE), whereas stripping `Conv1d` biases (Variant C) cut At.% MAE by **3.4×** (`5.435% → 1.590%`) and Peak% error from `17.02% → 6.28%`.
2. **Die-Mean=1 renormalization is exact for Atomic-%:** Comparing Variant C vs. D confirms identical At.% MAE (`1.590%` across every element) while lowering Test Peak% error (`6.28% → 4.93%`).
3. **Receptive field vs. inter-tool shift $\Delta E$:** `k=5` (Variant E, half-RF = 6 pts) failed to bridge the `-0.9 eV` shift (9 pts on `0.10 eV/pt` grids). The receptive field must exceed $|\Delta E|$ in grid points, while `ResNet1D` still compromises when different regions have different `eV/pt` spacings—motivating a coordinate-aware `PhysTransfer1D`.

### B. Practical Strategy When Take-Off Angle Specs Are Unavailable

No algorithm can infer an unknown $\theta_B - \theta_A$ or thickness-dependent flood-gun shift from a single fixed QC thickness alone. The recommended order of operations is:
1. **Test Strict 1-Homogeneity on production data first (zero `PMG_E` in training)** to separate ML bias/BatchNorm collapse from true physical geometry coupling.
2. **If smooth thickness-dependent error remains across `0.3–6 nm`, use either:**
   - **Minimal `PMG_E` anchors:** Add 3–4 paired `PMG_E` sessions spanning the extremes (e.g., `~0.4–0.5 nm`, `~5–6 nm`, and high oxidation) into `train`, keeping all other `PMG_E` recipes in `test`.
   - **Blanket reference monitor wafers (zero `PMG_E` product wafers needed):** Measure two thicknesses of a standard blanket reference film (e.g., thermal `SiO2/Si`) once on both tools to extract the hardware constant $\frac{1}{\cos\theta_B} - \frac{1}{\cos\theta_A}$ from $\ln(I_{\text{sub},B} / I_{\text{sub},A})$ vs. thickness.
