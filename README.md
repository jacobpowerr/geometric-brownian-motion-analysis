# Modeling Uncertainty: Why Gaussian Markets Fail

A short exploration of geometric Brownian motion, what it assumes about the world,
and how those assumptions break when markets show fat tails and extreme events.

## Overview

This project simulates stock prices using a multivariate geometric Brownian motion (GBM)
model. The GBM assumes normally distributed log-returns and constant volatility.
I used historical price data from several tickers and compared the simulated
portfolio to the real one.

## Visualization

Below is the simulated portfolio (blue) compared to the actual market performance (orange).  
The predicted range captures the real portfolio within its 5–95% confidence band,  
yet the **actual path is far more erratic and asymmetric** than the smooth distribution suggests.

![Portfolio Simulation](gbm_portfolio_simulation.png)

This gap between the *model’s expectation* and *reality’s texture* captures the core problem with Gaussian-based assumptions:  
they can estimate average behavior but fail to represent **how volatility truly unfolds over time**.  
The real market path moves in bursts and lulls, clustering risk in ways the model cannot predict—  
a signature of **fractal, nonlinear dynamics** rather than neat randomness.

## Key Insight

While the GBM predicts a tidy cone of probable outcomes, real prices often wander far outside it.  
Markets are not Gaussian—they are turbulent, self-referential, and shaped by feedback loops that create **fat tails** and **volatility clustering**.

Across decades of financial history, risk models built on normal distributions have failed to anticipate extremes.  
The flaw lies not in mathematics itself, but in our attempt to model a **wild system** with a **tame equation**.  
Gaussian models compress uncertainty into smooth curves; reality expands it into avalanches.

A more **antifragile perspective** doesn’t seek tighter predictions—it seeks models that *live* with randomness.  
This includes approaches inspired by **Benoît Mandelbrot’s fractal geometry**, which describe markets as **scale-invariant**—patterns that repeat across minutes, days, and decades.  
Fractal models allow volatility to be irregular, clustered, and self-similar, rather than constant.  
They accept that large movements are not outliers but *structural features* of financial systems.

In this sense, **antifragile models** aren’t built to eliminate noise; they are built to survive—and even learn from—it.  
They thrive not by forecasting the future, but by remaining flexible when it refuses to behave.

## Takeaway

Markets are not linear machines; they are fractal ecosystems.  
Where Gaussian models smooth away uncertainty, **antifragile frameworks** seek to **harness it**—accepting that volatility, feedback, and surprise are not bugs but the engine of evolution.  
Fractal and scale-invariant models, unlike Gaussian ones, reflect the self-similarity and wild variability observed in real data.  

Mathematical precision remains essential, but resilience demands flexibility.  
The future will not belong to those who predict best, but to those whose models—and mindsets—**benefit from being wrong.**
