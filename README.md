# Monte Carlo Option Pricing

A simple Python project to simulate **European call and put options** using **Monte Carlo** and **Geometric Brownian Motion (GBM)**.  

- Vectorized simulation of stock price paths.  
- Calculates option prices and **95% confidence intervals**.  
- Sweep across multiple volatilities and visualize results.  

---

## Requirements

- Python 3.x  
- `numpy`, `matplotlib`

Install dependencies:  
```bash
pip install numpy matplotlib
```
---
## Usage
```python
import numpy as np
from walk import MonteCarloOption

sigmas = np.linspace(0.1, 0.9, 9)
mc_option = MonteCarloOption(S0=100, K=105, T=1, r=0.05, n_simulations=10000, random_seed=42)
mc_option.volatility_sweep(sigmas, plot=True)
```
