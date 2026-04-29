### The Bayesian Battleship Benchmark $(B^3)$: Evaluating LLM Sequential Decision Making

The Bayesian Battleship Benchmark evaluates the sequential decision-making behavior of large language models (LLMs) in the game *Battleship*. Model performance is compared against Bayesian decision policies that act using the posterior distribution over ship locations.

This repository contains the code and logs required to reproduce the results presented in the associated technical write-up (linked [here](https://wesley-demontigny.github.io/bayesian/probability/2026/04/29/B3.html)). I have compressed several of the output folders to prevent there from being an absurd number of files. Unfortunately, the Bayesian policies had too many runs to realistically include them in the repo. I'll happily share these files upon request, but you could also re-run the scripts and obtain the same results.

This codebase evolved organically during development and is structured as a collection of utility scripts rather than a fully modularized package. Early work focused on Bayesian decision policies, with LLM evaluation introduced later as a benchmarking component. As a result, some scripts share functionality in a non-centralized manner, and helper functions may be defined and reused across multiple files.

Below is a brief description of each script:

| File | Description |
|------|-------------|
| `Game.py` | Defines core game objects, including ships, boards, and cells. |
| `BoardSMC.py` | Implements a sequential Monte Carlo (SMC) sampler to approximate the posterior distribution over ship configurations. |
| `InteractiveMode.py` | Provides an interactive interface for playing against a maximum a posteriori (MAP) Bayesian strategy. Originally used for early policy validation. |
| `BenchmarkBattleMode.py` | Simulates head-to-head matches between two strategies with real-time visualization. |
| `LlmReplay.py` | Runs a game using an LLM policy and saves an animation of the gameplay. Used primarily for exploratory analysis. |
| `LlamaHelper.py` | Utility for initializing and reusing a `llama_cpp` model instance to avoid repeated construction overhead. |
| `CompareEnumeratePosterior.py` | Computes logits for model actions by enumerating completions from open-weight LLMs (e.g., LLaMA, Gemma). Also supports sampling-based approximation of completion probabilities via API models. |
| `ExperimentRunner.py` | Executes simulations or inference runs using a specified strategy. Outputs results and gameplay animations to disk. |
| `AnalyzeExperiments.py` | Performs downstream statistical analysis and generates plots from experiment outputs. |