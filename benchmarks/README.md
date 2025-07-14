# Benchmarks

Small, self-contained timing scripts. These measure *latency*, not audio
quality — there is no reference dataset here.

## `bench_sampler.py`

Times the reverse diffusion process for the `tiny` preset across DDIM step counts
and compares against full-schedule DDPM.

```bash
python benchmarks/bench_sampler.py
```

Example shape of the output (numbers depend on your CPU):

```
sampler        steps   seconds/gen
----------------------------------
ddim              10        0.05xx
ddim              25        0.12xx
ddim              50        0.24xx
ddpm             200        0.95xx
```

The takeaway is the usual diffusion trade-off: DDIM reaches a usable sample in a
fraction of the steps DDPM needs, at some cost in fidelity.
