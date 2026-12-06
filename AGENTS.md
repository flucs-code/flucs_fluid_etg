# Working on this flucs system plugin

## Shared framework guidance

Before running, implementing, testing, or modifying this system, read
`AGENTS.md` and `src/flucs/solvers/fourier/fourier_system.md` in the compatible
core flucs checkout. These provide the shared workflows and numerical contracts;
this repository retains responsibility for its physical model and references.
Locate core through the active installation or workspace rather than assuming
a fixed path. Match the core checkout to the plugin's development state.

Remote copies on GitHub's `main` branch:
[core agent guide](https://github.com/flucs-code/flucs/blob/main/AGENTS.md) and
[Fourier system guide](https://github.com/flucs-code/flucs/blob/main/src/flucs/solvers/fourier/fourier_system.md). Prefer the compatible local versions when
working on development branches.
