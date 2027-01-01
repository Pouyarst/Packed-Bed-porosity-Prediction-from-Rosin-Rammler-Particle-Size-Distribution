# Packed-Bed Porosity Prediction

This work investigates the effect of particle size distribution on the bulk porosity of randomly packed beds of spheres. The particle sizes follow a Rosin–Rammler distribution. A mixed polynomial–logarithmic correlation was developed using machine-learning regression to estimate porosity directly from the shape parameter of the distribution.

![Averaged porosity and regression model](figure3.png)

*Fig. 3 from the conference paper. Comparison of averaged data and the fitted correlation. The original plotting script adjusts the endpoint values for this figure.*

## Method

The Rosin–Rammler cumulative distribution is defined as

$$
F(d)=1-\exp\left[-\left(\frac{d}{\lambda}\right)^k\right]
$$

where $\lambda$ is the scale parameter and $k$ is the shape parameter. Low values of $k$ correspond to broader particle size distributions, while higher values approach a monodisperse distribution.

Packed beds were generated using Blender's rigid-body physics engine to simulate gravitational settling in a cylindrical column. The ratio of column radius to the scale parameter was fixed at 10. The final sphere centres and radii were exported to Excel, and the bulk porosity was calculated from the solid and bed volumes.

Three numerical datasets were used to reduce the effect of stochastic variations. Polynomial models augmented by a logarithmic term were evaluated using five-fold cross-validation. A second-degree polynomial with ln($k$) gave the lowest cross-validation MAE.

## Results

Broader particle size distributions yielded denser packings with lower bulk porosity. As $k$ increased, the porosity increased toward a plateau.

The final correlation reported in the paper is

$$
\varepsilon(k)=0.38594-0.0101k+0.000278k^2+0.04805\ln(k),\qquad 2\leq k\leq12
$$

The fitted model achieved **R² = 0.9253** on the 49 retained observations.

## Files

| File | Description |
| --- | --- |
| `PBR5.py` | Original Blender simulation and porosity calculation script |
| `regg.py` | Original regression, model selection and Excel export |
| `plots.py` | Original plotting script |
| `porosity_vs_k_avg.xlsx` | Original averaged dataset, including individual realizations |
| `porosity_vs_k_avg_poly_and_exp_models.xlsx` | Original workbook with model predictions |
| `figure3.png` | Regression figure extracted from the conference paper |

## Running the regression

Run from the repository directory:

```bash
pip install numpy pandas scikit-learn openpyxl matplotlib
python regg.py
python plots.py
```

The regression writes its predictions to the model workbook. The plotting script uses both Excel workbooks to produce three figures.

The Blender script requires Blender's Python environment, NumPy, pandas and openpyxl. It uses the original Windows output paths, which must be configured for the local machine. It clears the current Blender scene, so use a separate empty session.

### Notes on the archived files

All three Python scripts and both Excel workbooks are unchanged. The regression excludes the row at $k=2.2$ due to an anomalous value in one realization. At $k=12$, the workbook contains only one realization. The plotting script adjusts the endpoints for visualization. The archived simulation script uses the maximum sphere-centre height, whereas the paper defines effective bed height in Eq. (2); its parameter sweep also starts at 2 rather than 2.2. These files are retained as originally written.

## Reference

P. Rastgaran, M. Rahmani, and A. M. Rastgaran (2026). *Packed-Bed Porosity Prediction from Rosin-Rammler Particle Size Distribution using Machine-Learning Regression*. 13th International Chemical Engineering Congress & Exhibition (IChEC), Tehran, Iran. Paper 1380.
