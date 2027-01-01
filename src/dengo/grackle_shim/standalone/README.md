# dengo-grackle: run your Enzo simulation with dengo in place of Grackle

This is a `libgrackle` with the Grackle 3.4.1 API whose chemistry and cooling
come from dengo. Enzo needs **no source changes**. It needs only `make` and a
C++ compiler: no Python, no dengo install, no data file.

## 1. Build

    make && make check && make install PREFIX=$HOME/dengo-grackle

`make check` should end with `check: OK`.

## 2. Check your parameter file

Only Grackle's 9-species primordial network is covered:

    use_grackle            = 1
    with_radiative_cooling = 1
    MultiSpecies           = 2
    MetalCooling           = 0
    UVbackground           = 0
    Gamma                  = 1.6667

So: no HD, metals, dust, UV or Lyman-Werner background, self-shielding,
radiative transfer or Case B. `three_body_rate` (0-5), `cie_cooling` and
`h2_optical_depth_approximation` work as in Grackle. With anything else, Enzo
stops at startup and the log names each unsupported setting; it never quietly
ignores one. Use the same parameter file for both runs.

## 3. Run

**If your Enzo links a shared Grackle 3.4.1** (`ldd enzo.exe | grep grackle`),
there is nothing to rebuild. Run the same binary twice:

    mpirun -np 16 ./enzo.exe -d run.enzo                                  # Grackle
    mpirun -np 16 env LD_PRELOAD=$HOME/dengo-grackle/lib/libgrackle.so \
        DENGO_GRACKLE_STATS=1 ./enzo.exe -d run.enzo                      # dengo

Don't do this with any other Grackle version: the structs in `grackle.h`
change between versions. Rebuild instead.

**Otherwise, build a second Enzo** against the install prefix:

- CMake: `-DENZO_USE_GRACKLE=ON -DGRACKLE_ROOT=$HOME/dengo-grackle`
- Makefiles: point the Grackle install path in your `Make.mach.*` at the
  prefix, then `make grackle-yes`, `make clean`, `make`.

At run time, put `$HOME/dengo-grackle/lib` in `LD_LIBRARY_PATH`. Enzo's
CMake build writes `bin/enzo` into the source tree, so copy the first binary
out of the way before building the second.

**Check that you really got dengo:** the log says `dengo-grackle: Grackle
3.4.1 API backed by dengo's primordial network`.

Enzo must use 64-bit baryon fields (`precision-64`, the default).

## What to expect

Small AMR cosmology run (32^3 root grid, 4 levels, to z = 3), one Enzo binary
run both ways as above. The AMR hierarchies have the same number of cells.

| at z = 3 | dengo vs. Grackle |
|---|---|
| mean T | +4.5% |
| mean H2 fraction | +0.7% |
| mean e- fraction | +6.1% |
| max density | -7% |
| max H2 fraction | -53% (at the 1e-4 level) |
| wall time | 68 s vs. 60 s |

One-zone free-fall collapse:

| n_H [cm^-3] | T: Grackle, dengo [K] | f_H2: Grackle, dengo |
|---|---|---|
| 1e4 | 322, 319 | 1.5e-3, 1.6e-3 |
| 1e8 | 908, 908 | 2.8e-3, 3.0e-3 |
| 1e12 | 1496, 1553 | 0.64, 0.65 |
| 1e13 | 2025, 2204 | 0.44, 0.24 |
| 1e14 | 2066, **5773** | 0.63, **2e-6** |
| 1e16 | 1943, 2828 | 0.75, 0.44 |

**Known differences**

- **Above n_H ~ 1e13 cm^-3, don't trust the comparison yet.** In this test
  dengo dissociates its H2 where Grackle stays molecular. We don't know why.
- dengo has no collisional ionization by neutrals (Grackle's k57 and k58), so
  *completely* neutral gas heated to ~1e4 K stays neutral. The usual residual
  ionization (~1e-4) is enough to avoid this.
- dengo's CIE cooling rate is 2x Grackle's, and its H2-H cooling is the
  Glover & Abel (2008) fit, where Grackle's default is Lique (2015).
- dengo's tables span 10 K to 1e8 K; rates are held constant outside that.

## Knobs

- `DENGO_GRACKLE_STATS=1`: print cell counts, sub-steps and time spent in
  chemistry when Enzo exits (one line per rank).
- `DENGO_GRACKLE_ERROR_TOLERANCE` (default 0.1): smaller is more accurate and
  slower. If a difference looks suspicious, try 0.01 to see whether it is the
  solver or the rates.
- `make clean && make OPENMP=1`: threaded build, for non-MPI runs. The default
  is serial, because otherwise every MPI rank would start a thread per core.

## If something goes wrong

Please send the Enzo log, the parameter file and the `VERSION` file.
