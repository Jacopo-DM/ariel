# PLAN

format: plan-tree 1

## Goals

### G0 upkeep

Work that no goal planned: known problems, small repairs and leftovers of finished goals.

- done: 0 since 2026-12-08
- G0T1 make the unit tests pass on the Mac
  - status: proposed
  - priority: 2
  - check: `uv run --locked pytest -q`
  - files: tests/unit/test_gecko_trials.py, tests/unit/test_opengl/test_gl_backend.py
  - note: was a known problem; the check runs on the Mac. Three unit tests fail on the Mac clone (`~/Documents/projects/code/2xx_libs/205_ariel`, macOS arm64, Python 3.12.9, MuJoCo 3.16.0; found 2026-10-24, on `main` at `849ac5b` and on `remove-polars`); 1999 of 2003 pass there. `tests/unit/test_gecko_trials.py::test_walking_the_found_gait_gives_its_distance_in_a_worker` and `::test_walk_timed_returns_the_distance_and_seconds` compare a walked distance exactly: they expect `2.439762899408016`, the Linux value, and the Mac gives `2.4397628973114225`. `tests/unit/test_opengl/test_gl_backend.py::test_import_renderers_probes_once_for_real` expects the probe to try `{egl, glfw, osmesa}`, but on macOS only `glfw` is valid (DESIGN.md, the manager). The lines after the failing asserts (`test_gecko_trials.py` 72-73 and 261, `test_gl_backend.py` 442-452) then go unrun, so coverage is 99% and the floor fails. Not fixed; the tests pass on the Linux clone.
- G0T2 find and fix the directional bias of NDE bodies
  - status: proposed
  - priority: 2
  - check: user. In the `body_density` notebook, read the counts per core face for one network shared by every body: no face is favoured or empty any more.
  - files: tests/functional/body_phenotypes/body_density.ipynb
  - note: was a known problem. Directional bias in random bodies (2026-10-22, reported by a student with a top-down density picture of NDE bodies; reproduced in `tests/functional/body_density.ipynb`, 100 random bodies per genotype, seed 42). One `NeuralDevelopmentalEncoding` shared by every body, as an evolutionary run must keep it, with genes in U(0, 1): all 100 bodies have a module on the core's RIGHT face and none on its LEFT face; with genes in U(-8192, 8192), the A3 template's range, RIGHT 88, FRONT 54, LEFT 50, BACK 42. With the core's TOP and BOTTOM faces back (2026-10-23): U(0, 1) gives RIGHT 100, TOP 100, LEFT 0, BOTTOM 1; U(-8192, 8192) gives RIGHT 87 and BACK 34. A fresh network per body (the A3 template, the `nde` notebook) shows no bias (50 to 60 per face), but then the random weights, not the genes, make the body. Not fixed; the cause inside the network (input scale, default init, sigmoid outputs fed to HPD's argmax) is not yet found. The notebook's last cell pins the numbers and fails when a fix lands.
- G0T3 let the multithreaded example run with a small population
  - status: proposed
  - priority: 2
  - check: `uv run --locked python examples/re_book/1_brain_evolution_multithreaded.py --population 2 --budget 3 --dur 1 --workers 1`
  - files: examples/re_book/1_brain_evolution_multithreaded.py
  - note: was a known problem. `examples/re_book/1_brain_evolution_multithreaded.py` passes `--population` straight to Nevergrad's CMA-ES, which fails on the second generation when it is below CMA-ES's own minimum (`ValueError: Found unused injected direction/solutions` at `--population 2`; the default 10 works); `1_brain_evolution_multiprocessing.py` already raises the population to that minimum (4 + 3 ln(number of weights), made even). Found in examples-revision ER7, not fixed: the user kept the trio as separate files. The runner uses `--budget 1`, so it does not reach a second generation.
- G0T4 clear the errors and warnings of the docs build
  - status: proposed
  - priority: 3
  - check: user. Read the end of the docs build log: no docutils error, and only the warnings you accept.
  - note: was a known problem. The docs build (`uv run sphinx-build -b html docs docs/_build`, CI: `.github/workflows/sphinx.yml`; `uv run --no-sync sphinx-autobuild --open-browser docs docs/_build` for live reload, not run here) ran here on 2026-10-21 after the user installed the system `pandoc`: exit 0, 91 warnings, 5 docutils errors (80 warnings and the same 5 errors after the docs prune the same day, 71 after the gecko picture `docs/resources/ARIEL_IRLvsSIM_gecko.png` was restored from `c8bf110` (it had been deleted upstream in `fdf454c`; it was PNG data named `.jpg`, so it is `.png` now, compressed 582 KB to 114 KB with the template `tools/compress_images.py` run from `~/Functions`); 3 of the warnings are the orphan pages `docs/CODE_OF_CONDUCT.md`, `_extra/ariel_ideas.md` and `_extra/config_steps.md`, kept on purpose) (DESIGN.md Decisions, dependency clean-up). The Sphinx workflow passed on the fork on 2026-10-17. On 2026-10-21, before and after the dead-weight removal, `grep -c WARNING` on the build log counted 77 lines and `grep -c ERROR` 5 (a line count, not the total Sphinx prints).
- G0T5 keep two writers inside `__data__`
  - status: proposed
  - priority: 3
  - check: user. Say whether `IdManager` and `BaseWorld` should write where they do; if not, the new places are in use.
  - files: src/ariel/body_phenotypes/robogen_lite/cppn_neat/id_manager.py, src/ariel/simulation/environments/_base_world.py
  - note: was a known problem; moving them changes behaviour. Writes outside `__data__/` found by the 2026-10-22 audit (G3, to confirm by eye, not fixed): `IdManager` in `body_phenotypes/robogen_lite/cppn_neat/id_manager.py` defaults `save_path` to `id_state.json` in the current folder; `BaseWorld` (`simulation/environments/_base_world.py:447`) writes its precompiled XML into `src/ariel/simulation/environments/pre_compiled/`, inside the package (`tools/compile_terrains.py` uses it). Either may be what was meant; moving them is a behaviour change for the user.
- G0T6 save cpg_locomotion's output without a dead path
  - status: proposed
  - priority: 3
  - check: `! grep -qE 'ariel-physical-checks|sweet-haslett' tests/functional/simulation/cpg_locomotion.ipynb`
  - files: tests/functional/simulation/cpg_locomotion.ipynb
  - note: was a known problem. `tests/functional/cpg_locomotion.ipynb`'s saved output prints the folder of the run that saved it (servo-dynamics SD4 ran it in the worktree `/home/jmdm/projects/ariel-physical-checks`, since removed), so its "saved in" line names a path that no longer exists until the notebook is next run in place. On 2026-12-08 the saved path is the removed worktree of goal parallelism.
- G0T7 let a control loop act between the steps of a video frame
  - status: proposed
  - priority: 3
  - check: `uv run --locked pytest -q --no-cov tests/unit -k video_control_between_steps`
  - files: src/ariel/rendering/renderers.py
  - note: was a known problem. `video_renderer` and `tracking_video_renderer` (`src/ariel/rendering/renderers.py`) step several physics steps per frame with `mj_step(..., nstep=...)`, so a control loop that must act between steps (the Tegotae load input in `cpg_locomotion`) cannot run inside them; `cpg_locomotion` films its own trial loop instead. (Their speed bug, found the same day, is fixed: they read MuJoCo's default 2 ms timestep instead of the model's 3.75 ms and played videos 1.8 times too fast; DESIGN.md Results, 2026-10-22.)
- G0T8 make the CPGs less sensitive to the step size
  - status: proposed
  - priority: 3
  - check: user. Read the output difference of `SwingStanceCPG` and `NaCPG` between the two call intervals, and accept it.
  - note: was a known problem. CPG integration is explicit Euler with sub-steps of at most `dt` (0.01 s), and two models are sensitive to the step size: over 10 s of 1 Hz, calling every 0.125 s (sub-steps of 0.0096 s) against every 0.005 s gave outputs that differ by up to 0.27 rad for `SwingStanceCPG` (its `beta = 50` makes the y axis stiff) and 0.36 rad for `NaCPG` (its derivative constraint scales with the step), against 0.08 for `HopfCPG` and 0.01 for `PhaseCPG` (measured 2026-10-21, scratch script). A one-long-call against its own sub-steps is exact (`test_one_long_call_equals_its_sub_steps`); the difference is only the step length. Not fixed: a smaller default `dt` or a better integrator would change every saved gait.
- G0T9 check the OpenGL choice on macOS and Windows
  - status: proposed
  - priority: 3
  - check: user. Read the output of `python -m ariel.opengl.gl_manager` on a Mac and on Windows: each picks a backend that works.
  - note: was a known problem. gl-autodetect (the last task in Tasks, done on this machine 2026-10-21) was first run on a machine where all three OpenGL backends fail (no display, no libEGL, no OSMesa). Since 2026-10-20 this machine has working egl and osmesa backends (the user fixed the setup; the probe selects osmesa), and the success path ran here: the probe on 2026-10-20 and `tools/render_floors.py` on 2026-10-21 (CLAUDE.md commands). A run on macOS or Windows is still missing; `python -m ariel.opengl.gl_manager` on such a machine would show it. The examples that render import `ariel.rendering` before `mujoco` since examples-revision ER3 (2026-10-22), so they use the backend ARIEL picks; before, they kept MuJoCo's default backend.
- G0T10 make feature-dashboard installable and clean
  - status: proposed
  - priority: 3
  - check: user. On `feature-dashboard` the dashboards start, and ruff and mypy pass.
  - note: was a known problem and a Tier 3 item (characterisation tests for the dashboards, to revisit on that branch). `feature-dashboard` (rebuilt 2026-10-18 as `main` plus the five dashboard files and `visualisation/__init__.py` from the old branch, one commit, on `fork`) has none of the dependencies the dashboards need: `panel`, `plotly`, `nicegui`, `kaleido`, `pyvista` (and `pandas`, `json5`, which no `pyproject.toml` ever declared) are missing from its `pyproject.toml`, and the files were never linted or type-checked under the current policy, so `ruff` and `mypy` fail on them there. Adding the dependencies needs approval by name.
- G0T11 clear the pydoclint findings
  - status: proposed
  - priority: 3
  - check: `uv run --locked pydoclint src`
  - note: was a known problem and a Tier 3 item. `uv run pydoclint src` reports 166 findings (mostly DOC111/DOC301: type hints in docstrings, `__init__` docstrings). Its pre-commit hook was left out on purpose (user's choice, T17); `[tool.pydoclint]` in `pyproject.toml` is kept.
- G0T12 stop two imports from replacing the traceback printer
  - status: proposed
  - priority: 3
  - check: `! grep -qE '^install\(' src/ariel/ec/genotypes/nde/nde.py src/ariel/ec/optimizers/revde.py`
  - files: src/ariel/ec/genotypes/nde/nde.py, src/ariel/ec/optimizers/revde.py
  - note: was a known problem. Import side effect left in place (found 2026-10-21 by the dead-weight sweep, not changed: it changes behaviour): `ariel.ec.genotypes.nde` and `ariel.ec.optimizers.revde` call `rich.traceback.install(show_locals=False)` when imported, which replaces the traceback printer of the whole Python process.
- G0T13 make 3_body_brain_lr repeat itself
  - status: proposed
  - priority: 3
  - check: user. Read three runs with seed 42: the same best fitness each time. Say too whether older children should mutate.
  - files: examples/re_book/3_body_brain_lr.py
  - note: was a known problem. `examples/re_book/3_body_brain_lr.py` does not repeat itself: three runs with the same seed (42, set for `random` and `numpy`) on 2026-10-22 gave best fitness -1.79, -2.23 and -2.25. `Genome.mutate` draws from the seeded `random`, so the difference comes from somewhere else (a set's order, which changes between processes, or Nevergrad or torch, which the script does not seed); not looked into further (goal examples-revision, ER6). Its `mutation` also mutates the body of every individual still tagged `"mut": True`, so older children get a new body each generation; ER6 made such a body learn its brain again (before, a body with a different number of hinges kept the old brain and crashed with `ValueError: Parameter vector has incorrect size for group 'phase'`), but whether older children should mutate at all is the author's choice and was left as it is.
- G0T14 make two brain-evolution examples repeat themselves
  - status: proposed
  - priority: 3
  - check: user. Read two runs of each script with the same arguments: the same best fitness.
  - files: examples/re_book/1_brain_evolution.py, examples/re_book/1_brain_evolution_multithreaded.py
  - note: was a known problem. `examples/re_book/1_brain_evolution.py` (CMA-ES from `evotorch` until parallelism P5, nevergrad since, still with its first guess from the unseeded `np.random`) and `1_brain_evolution_multithreaded.py` (first guess from the unseeded `np.random`) give a different best fitness on each run with the same arguments (1.9714 and 1.8664 for the plain one, 2026-10-22); the multiprocessing variant and scripts 4 and 5 repeat exactly. Not looked into.
- G0T15 explain the one stalled OSMesa run
  - status: proposed
  - priority: 3
  - check: user. Read the cause, or agree that it will not be looked for.
  - files: examples/re_book/1_brain_evolution_multithreaded.py
  - note: was a known problem. One run of `re_book/1_brain_evolution_multithreaded.py` on OSMesa, before examples-revision ER5, stalled after its evolution (idle, killed after 5 minutes); not reproduced in 11 later OSMesa runs, before or after ER5, and not explained.
- G0T16 test what the examples compute
  - status: proposed
  - priority: 3
  - check: user. Say which results of `examples/` should be pinned, and see the tests pass.
  - note: was a known problem. Behaviour of `examples/` is pinned only by `tools/run_examples.py` (goal examples-revision): it shows that each script runs, not what it computes; `tests/functional/` holds only notebooks. Since GS8 every module in `src` has tests; the remaining uncovered code is listed under global-standard GS8.
- G0T17 bring the hardware branch to the lint policy
  - status: proposed, waits for the work on main to be done
  - priority: 3
  - check: user. On the branch `hardware`, `ruff check` and `ruff format --check` pass on `src/ariel/hardware`.
  - note: was an open question. The order the user approved puts it last. `ruff check src/ariel/hardware` reports 57 findings and `ruff format --check` would reformat 4 of 6 files (the code predates our policy). The branch itself is described in DESIGN.md Gotchas.
- G0T18 copy the notebook-folder path into the runner template
  - status: proposed, waits for the user
  - priority: 3
  - check: user. The kernel that the template starts finds the `.py` files beside a notebook, as this repo's does.
  - repo: ~/Functions
  - note: was left for the user by goal parallelism: the runner's `kernel_environment` change for the template `~/Functions/_rsync/python/tools/run_notebooks.py` (the function from `tools/run_notebooks.py` and `client.execute(env=kernel_environment(path.resolve().parent))`), not edited here because the template is the user's file and has drifted from this repo's copy in other ways. The `rglob` change that goal notebook-folders left is in the template on 2026-12-08, and the template has a `kernel_environment` of its own that reads `pytest.ini` and does not add the notebook's folder.
- G0T19 run parallel_timing on the Mac
  - status: proposed, waits for a quiet Mac
  - priority: 3
  - check: `uv run --no-sync python tools/run_notebooks.py tests/functional/simulation/parallel_timing.ipynb`
  - note: was left for the user by goal parallelism: no notebook has used the pool on the Mac yet, because the spawn pool has only run on the Linux machine; this is the first check there. Run the check on the Mac: the pool has already run on Linux.
- G0T20 write notebooks for the areas that have none
  - status: proposed
  - priority: 3
  - check: `! grep -E '^\| `(body_phenotypes/lynx_mjspec|ec/optimizers|visualisation/analysis)`' tests/functional/README.md | grep -q 'none yet'`
  - files: tests/functional/README.md
  - note: was left open by goal functional-notebooks: `lynx_mjspec`, `ec/optimizers` and `visualisation/analysis` (G3 covers only the `visualisation` row, so `analysis` needs its own notebook here); no notebook was approved for them.
- G0T21 run the rendering examples in CI
  - status: proposed
  - priority: 3
  - check: user. The CI log shows no SKIP for a script that renders.
  - note: was a Tier 3 item of goal examples-revision: OSMesa on the CI runner, only if the user asks.
- G0T22 derive more MuJoCo settings from quantities
  - status: proposed
  - priority: 3
  - check: user. Say which of the scopes to build.
  - note: was a Tier 3 item of goal mujoco-units: scope B (actuator and joint templates) and C (material library) are the next goal, D (every per-element attribute) later. DESIGN.md Specs (physical-checks) calls the servo dynamics scope B, and goal servo-dynamics is done.
- G0T23 generate settings for Isaac Lab
  - status: proposed
  - priority: 3
  - check: user. Say whether ARIEL should have this back end.
  - note: was a Tier 3 item of goal mujoco-units.
- G0T24 study the timestep with fast gaits and other gamma values
  - status: proposed
  - priority: 3
  - check: user. Read the study's table.
  - note: was a Tier 3 item of goal mujoco-units: `gamma` and fast gaits were not exercised by the MU10 study.
- G0T25 split the files over 400 lines
  - status: proposed
  - priority: 3
  - check: user. Read the line counts of `tools/measure_structure.py` and accept them.
  - note: was a Tier 3 item of goal restructure: `na_cpg.py` (527 lines then), `genome.py` (624), `archive.py` (505, one cohesive class), `_base_world.py` (437) and the test files over 400 lines.
- G0T26 test the MUJOCO_GL import order further
  - status: proposed
  - priority: 3
  - check: `uv run --locked pytest -q --no-cov tests/unit/test_opengl -k import_order`
  - files: tests/unit/test_opengl/test_opengl_entry_point.py
  - note: was left by goal restructure: the order is pinned only for `import ariel` and `import ariel.opengl`.
- G0T27 limit a tree's size and depth after crossover
  - status: proposed
  - priority: 3
  - check: `uv run --locked pytest -q --no-cov tests/unit/test_ec -k crossover_limits`
  - note: was a Tier 3 item of goal cppn-working: `validate_tree_depth` is not called by `crossover_subtree`; the operators in `mutations.py` do not check size either.
- G0T28 run the notebooks in CI
  - status: proposed
  - priority: 3
  - check: user. The CI log lists the notebooks.
  - note: was a Tier 3 item of goal functional-notebooks (and of robot-pictures for its notebook): the hooks run them instead, and CI has no OpenGL.
- G0T29 write notebooks for the examples
  - status: proposed
  - priority: 3
  - check: user. Say whether `examples/` should have notebooks.
  - note: was a Tier 3 item of goal functional-notebooks: `examples/` stays outside.
- G0T30 run the notebooks inside pytest
  - status: proposed
  - priority: 3
  - check: user. Say whether pytest should run them.
  - note: was a Tier 3 item of goal functional-notebooks: slow (`speed_tests` takes about 105 s).
- G0T31 speed up the overlap repair with incremental checks
  - status: proposed
  - priority: 3
  - check: user. Read the repair time per body before and after.
  - note: was a Tier 3 item of goal no-overlap: to save the rebuild per round, only if the repair time becomes a problem (10.3 to 31.4 ms per body now).
- G0T32 name the prebuilt robots' parts as the constructor does
  - status: proposed
  - priority: 3
  - check: user. Say whether to rename them.
  - note: was a Tier 3 item of goal geometry-measures: other code may use the names.
- G0T33 let ty or pyright block a hook or CI
  - status: proposed
  - priority: 3
  - check: user. Say whether they should.
  - note: was a Tier 3 item of goal types-zero: not asked, and ty is before 1.0.

### G1 cpg-steering

A walking gecko steers to a target that moves, through one input vector that every CPG (the oscillator model that drives the joints) takes. The inputs are built; the notebook `cpg_steering` ran twice without reaching the measure. Spec, diagnosis and the sensors the real robot has: DESIGN.md Specs, cpg-steering.

- kind: new behaviour
- status: approved
- added: 2026-10-22
- check: user. In `cpg_steering`, on targets the search never saw, the steered CPGs get nearer than the unsteered `PhaseCPG`.

#### G1S1 a third run that steers

A third `cpg_steering` run starts from gaits that can turn and gets them to the targets.

- status: proposed
- check: user. Read the mean test distance per CPG and the paths of the third run in `cpg_steering`.

- G1T1 plan and run cpg_steering a third time
  - status: approved
  - priority: 1
  - check: user. Read the third run's table and paths in `cpg_steering`.
  - files: tests/functional/simulation/cpg_steering.ipynb
  - cost: about 1 h of work and 10 min of run on 16 workers
  - serves: the check of G1
  - note: was the next CPG step in Current state; the user's go-ahead of 2026-10-25: plan it next session, from HopfCPG seed 2 and PhaseCPG seed 2 of goal cpg-knobs, with a stronger servo penalty. The bearing is measured from each gait's own unsteered walking direction, which settles the known problem that the notebook measures it from the core's local x axis: x is not the front (measured directions in DESIGN.md Gotchas, cpg_steering's bearing). Steer only the gaits that can turn, route the bearing to the spine offset and the leg amplitudes only, score four or more target pairs per trial, and score the best candidate again on fresh pairs. The winners' parameters are in the git-ignored `__data__/cpg_knobs_videos/best.json` of the main checkout on the Linux machine; that file is not on the Mac.

### G2 docs-notebooks

All notebooks in `docs/source/` run, their content bugs from the audit of 2026-10-22 are fixed, each section ends with checks, and they run at push like the functional ones. Library behaviour stays the same. It was 15 notebooks then; on 2026-12-08 it is 13, once `vector_docs` is deleted. The approved text is in DESIGN.md Specs, docs-notebooks.

- kind: improvement
- status: approved
- added: 2026-10-22
- check: user. Every docs notebook passes at pre-push, every section of each ends with `assert` lines, and no saved output holds a personal path.

#### G2S1 every docs notebook runs and is right

Each docs notebook runs from top to bottom, and the bugs the audit found are gone.

- status: proposed
- check: `test ! -e docs/source/genotype_docs/vector_docs.ipynb && uv run --no-sync python tools/run_notebooks.py $(git ls-files 'docs/source/*.ipynb')`

- G2T1 fix robot_evolution
  - status: proposed
  - priority: 2
  - check: `uv run --no-sync python tools/run_notebooks.py docs/source/EA_intro/robot_evolution.ipynb`
  - files: docs/source/EA_intro/robot_evolution.ipynb
  - note: was a known problem (the notebook audit of 2026-10-22). `docs/source/EA_intro/robot_evolution.ipynb`: `crossover` sets `parent_i = parents[idx]` and `parent_j = parents[idx]`, so every child crosses a parent with itself; `individual_learn` runs CMA-ES with `pop_size = 30` and `budget = 50`, 1,500 fifteen-second simulations per robot, so the notebook never finishes (1 of 9 code cells has output); `EASettings(target_population_size=10)` against `POP_SIZE = 5`; leftover comments ("Currently Completed", "about_to_be_killed_lol", "Will probably have to fix the paths at some point", "# Ray for parallelisation" above `import torch`). Also: `docs/source/EA_intro/robot_evolution.ipynb` (run result): `DATA = Path(CWD / "__data__" / "Robot_Evolution"); DATA.mkdir(exist_ok=True)` has no `parents=True`, so it raises `FileNotFoundError` wherever `__data__` does not exist yet.
- G2T2 let the database notebooks find a database
  - status: proposed
  - priority: 2
  - check: `uv run --no-sync python tools/run_notebooks.py docs/source/Db_examples/db_with_pandas.ipynb docs/source/Db_examples/db_with_sqlite3.ipynb`
  - files: docs/source/Db_examples/
  - note: was a known problem (the notebook audit of 2026-10-22). `db_with_pandas` and `db_with_sqlite3` fail with `OperationalError: unable to open database file`: they read `__data__/database.db`, which only exists after an evolution run wrote it, and they say nothing about producing it. The third, `db_with_polars`, was deleted on 2026-10-24.
- G2T3 import ariel.rendering before MuJoCo
  - status: proposed
  - priority: 2
  - check: user. The three notebooks run on a machine without a display, with `MUJOCO_GL` unset.
  - files: docs/source/genotype_docs/nde_docs.ipynb, docs/source/genotype_docs/cppn_docs.ipynb, docs/source/robot_systems/modular_robots.ipynb
  - note: was a known problem (the notebook audit of 2026-10-22). `nde_docs`, `cppn_docs` (`import mujoco` before `from ariel.rendering import ...`) and `modular_robots` (its `helper.py` loads MuJoCo first) break the rule in CLAUDE.md Things that bite: without `MUJOCO_GL` set, MuJoCo falls back to GLFW and they fail on a machine without a display (`GLFWError`, `FatalError: an OpenGL platform library has not been loaded`).
- G2T4 delete vector_docs and its toctree entry
  - status: approved
  - priority: 2
  - check: `test ! -e docs/source/genotype_docs/vector_docs.ipynb && ! grep -rq vector_docs docs/source`
  - files: docs/source/genotype_docs/vector_docs.ipynb
  - note: the user chose this on 2026-10-22.
- G2T5 name the operators that exist in nde_docs
  - status: proposed
  - priority: 3
  - check: `! grep -qE 'one_point_crossover|swap_mutation|shuffle_mutation' docs/source/genotype_docs/nde_docs.ipynb`
  - files: docs/source/genotype_docs/nde_docs.ipynb
  - note: was a known problem (the notebook audit of 2026-10-22). `docs/source/genotype_docs/nde_docs.ipynb`: its operator tables name `one_point_crossover`, `n_point_crossover`, `uniform_crossover`, `swap_mutation`, `gaussian_mutation`, `shuffle_mutation`; the code has `Crossover.one_point`, `Crossover.n_point`, `Crossover.uniform` (`src/ariel/ec/crossover.py`) and the mutators' `gaussian` and `swap` (`src/ariel/ec/generators/float_mutator.py`), and no shuffle mutation. Its last cell is empty.
- G2T6 refill the emptied cells of tree_docs
  - status: proposed
  - priority: 3
  - check: user. Read `tree_docs`: every cell does something, and it writes no file into the working folder.
  - files: docs/source/genotype_docs/tree_docs.ipynb
  - note: was a known problem (the notebook audit of 2026-10-22). `docs/source/genotype_docs/tree_docs.ipynb`: cells emptied by an old lint pass that removed `print` calls, leaving `for _nid, _ndata in genome.nodes.items(): pass`, `with ... open(...) as f: pass`, unused `before = len(...)` and `depth`, `within_limit`; it writes `my_genome.json` into the working folder; its last cell is empty.
- G2T7 handle an empty body in cppn_docs
  - status: proposed
  - priority: 3
  - check: user. Read `cppn_docs`: an empty body is caught before `world.spawn`.
  - files: docs/source/genotype_docs/cppn_docs.ipynb
  - note: was a known problem (the notebook audit of 2026-10-22). `docs/source/genotype_docs/cppn_docs.ipynb`: `genome_to_robot` returns `None` for an empty body and the next cell passes it to `world.spawn` unchecked.
- G2T8 name the right controller in lynx_arm
  - status: proposed
  - priority: 3
  - check: user. Read `lynx_arm`: the heading, the code and the text agree.
  - files: docs/source/robot_systems/lynx_arm.ipynb
  - note: was a known problem (the notebook audit of 2026-10-22). `docs/source/robot_systems/lynx_arm.ipynb`: the heading says "Define the Random Controller" but `run` uses `sine_controller`; `random_controller` is never used; the text says the arm is "still work in progress".
- G2T9 bring the scripts beside the notebooks to the current API
  - status: proposed
  - priority: 3
  - check: user. `fitness_plot.py` and the cells ty named match the current API.
  - files: docs/source/EA_intro/
  - note: was a known problem (stale imports). ty in the editor (2026-10-21, before `ty.toml` excluded `docs/`) showed calls in `docs/source/EA_intro/` (`fitness_plot.py`, the notebooks) that no longer match the current API: arguments to `NeuralDevelopmentalEncoding`, the controller, `TreeGenome` methods and `crossover_subtree`, an invalid `forward` override, `to_dict` on the wrong type.

#### G2S2 every section has checks

Every section of every docs notebook ends with `assert` lines, and no saved output holds a personal path.

- status: proposed
- check: `uv run --locked pytest -q --no-cov tests/unit/test_notebook_sections.py -k docs && ! grep -rqE '/home/|/Users/|Users\\\\' docs/source --include='*.ipynb'`

#### G2S3 the docs notebooks run at push

The pre-push hook runs every docs notebook, a slow one with a smaller budget or the slow flag.

- status: proposed
- check: user. Read the log of a push: each docs notebook has a line.

### G3 robot-pictures

`plot_robot` draws a built robot as pictures without OpenGL, and an opt-in `save_pictures` operation saves the best, median and worst robots of each generation. The goal and its proposals (a) to (d) are approved; the spec and the tasks are not (the user said "Not yet" on 2026-10-20). Success measure, decisions and spec: DESIGN.md Specs, robot-pictures.

- kind: new behaviour
- status: approved
- added: 2026-10-19
- check: user. The six criteria of the success measure in DESIGN.md Specs, robot-pictures, are met.

#### G3S1 robots drawn without OpenGL

`plot_robot(robot)` draws all 17 prebuilt robots in the seven views.

- status: proposed
- check: `uv run --locked pytest -q --no-cov tests/unit/test_visualisation/test_robot_plot.py`

- G3T1 draw the six projections
  - status: proposed
  - priority: 1
  - check: `uv run --locked pytest -q --no-cov tests/unit/test_visualisation/test_robot_plot.py -k projection`
  - files: src/ariel/visualisation/robot_plot.py, CLAUDE.md, CODEMAP.md
  - risk: low
  - cost: about 150 lines, no new dependency
  - serves: criteria 1 and 2
  - note: was V1. V1 Projections. `src/ariel/visualisation/robot_plot.py` with `plot_robot` for the six projections (geometry from the compiled model, view conventions, grid, gizmo, centred limits, world tick labels), exported from `ariel.visualisation`; the import rule in CLAUDE.md and CODEMAP.md. Tests: each view puts a brick on FRONT, one on LEFT and one on TOP where the convention says (checked on the face polygons of a 4-module body), a flipped axis is labelled, `grid=False` and `gizmo=False` leave no gridlines and no arrows, all 17 prebuilt robots draw, no `pyplot` figure is left open (`matplotlib.pyplot.get_fignums() == []`). Risk low, about 150 lines, no new dependency.
- G3T2 draw the perspective view
  - status: proposed
  - priority: 1
  - needs: G3T1
  - check: `uv run --locked pytest -q --no-cov tests/unit/test_visualisation/test_robot_plot.py -k perspective`
  - files: src/ariel/visualisation/robot_plot.py
  - risk: low
  - cost: about 80 lines
  - serves: criteria 1 and 2
  - note: was V2. V2 Perspective. The `perspective` view in the same function: `Poly3DCollection`, light factor, elevation and azimuth, true-proportion limits, tripod and grid. Tests: the light factor of an upward face is higher than a downward one, true proportions (equal limit ranges, box aspect 1:1:1), a changed azimuth changes the camera, switches, 17 robots. Risk low, about 80 lines.

#### G3S2 pictures saved during a run

An evolution run saves the pictures of the robots it was asked for.

- status: proposed
- check: `uv run --locked pytest -q --no-cov tests/unit/test_visualisation/test_save_pictures.py`

- G3T3 write save_pictures
  - status: proposed
  - priority: 1
  - needs: G3T2
  - check: `uv run --locked pytest -q --no-cov tests/unit/test_visualisation/test_save_pictures.py`
  - risk: medium
  - cost: about 120 lines
  - serves: criteria 3 and 4
  - note: was V3. V3 `save_pictures`. The `EAOperation`, the ranking, the folder layout and the generation check. Tests: toggles off write nothing, each toggle writes its two files, ranking in both directions, ties, unevaluated and dead individuals skipped, an empty population, the decode function is the one called (a repairing decode gives a repaired body), the population is returned unchanged, no figure left open. Then one small real EA run of 20 generations with all toggles on writes 120 files; record the time per picture in DESIGN.md Results. Risk medium (touches the `EA` loop only as a user of it), about 120 lines.

#### G3S3 a notebook and a docs page show it

A functional notebook and a page in the docs show the pictures.

- status: proposed
- check: user. Open the notebook and the docs page: both show the pictures.

- G3T4 write the visualisation notebook
  - status: proposed
  - priority: 2
  - needs: G3T3
  - check: `! grep -E '^\| `visualisation`' tests/functional/README.md | grep -q 'none yet' && uv run --no-sync python tools/run_notebooks.py tests/functional/visualisation/visualisation.ipynb`
  - risk: low
  - serves: criterion 6
  - note: was V4. V4 Notebook. `tests/functional/visualisation.ipynb` (the showcase body in all seven views, the same robot with the grid and gizmo switched off, three prebuilt robots, a tiny EA run that saves pictures and shows them) and its README row (`visualisation`; `visualisation/analysis` stays `none yet`). Risk low. Since goal notebook-folders the notebook goes into its package's folder.
- G3T5 write the docs page
  - status: proposed
  - priority: 2
  - needs: G3T3
  - check: user. Build the docs and look at the page: its figures are there.
  - risk: medium
  - serves: criterion 5
  - note: was V5. V5 Docs page. A short page in `docs/source/` with `.. plot::` figures from matplotlib's plot directive (`matplotlib.sphinx.plot_directive` in `docs/conf.py` extensions), so the figures are made at build time; run the docs build (never run locally so far) and record the result; if the whole build fails for a reason unrelated to the page, build the page alone and put the failure in Known problems. Risk medium (the docs build has never been run here). The docs build has run since, on 2026-10-21 (G0T4).
- G3T6 close the goal
  - status: proposed
  - priority: 2
  - needs: G3T4 and G3T5
  - check: user. DESIGN.md Results has the timings and the file count, and CODEMAP.md and CLAUDE.md name the new code.
  - note: was V6. V6 Close the goal. Move the spec to DESIGN.md Specs, results (the 6 and 7 view timings, the files per run), CODEMAP.md, CLAUDE.md, the one-line done entry here.
- G3T7 build the extras the spec leaves out
  - status: proposed
  - priority: 3
  - check: user. Say which of them you want.
  - note: was Tier 3: pictures of the old runs read from a database; a command line tool; ids printed on the modules; writing the pictures in a pool of processes (nothing is drawn from several processes today, so it is not needed).

### G4 speed-up

The four workloads (evolution run, simulation, body building, test suite) run faster, wall-clock time first, with behaviour unchanged. S1 and S2 are done and merged; the goal's kind and budget were never approved.

- kind: improvement
- status: proposed
- added: 2026-10-20
- check: user. Read the 10-run medians against the baseline and say whether the goal is met. A gain smaller than the spread does not count.
- measure: `uv run --no-sync python tools/benchmark.py --runs 10`
- repeats: 10
- baseline: 2026-10-20 on the Linux machine (AMD Ryzen 7 5800), wall median and spread: evolution 16.564 s (1.20), simulation 4.067 s (0.17), bodies 2.211 s (0.03), tests 74.356 s (3.9)

#### G4S1 a faster test suite

The test suite takes clearly less time than the 62.4 s it took after S1 and S2.

- status: proposed
- check: user. Read the 10-run median of the `tests` workload.

- G4T1 run the tests in parallel with pytest-xdist
  - status: proposed
  - priority: 2
  - check: `uv run --locked pytest -q -n auto`
  - risk: medium
  - cost: a new dependency, pytest-xdist, a few hundred KB with execnet from PyPI
  - note: was S3. Tier 2, S3 (not approved: the user said "not yet" on 2026-10-20; the suite is now 62.4 s after S1 and S2): pytest-xdist to run the suite in parallel. A new dependency (name pytest-xdist, source PyPI, a few hundred KB with execnet); needs the user's approval by name, source and size, and a check that the 100% coverage floor still holds with `pytest-cov` workers. Estimate (not measured): the suite should drop from 74 s towards 20 to 30 s on 8 cores, since 47.5 s is test time and the slow ones are independent processes. Risk medium: tests that share files or ports could fail in parallel.
- G4T2 fake the processes in the slowest tests
  - status: proposed
  - priority: 3
  - check: user. Say whether to do this.
  - note: was Tier 3 (d): making the slowest tests faster by faking the processes and kernels they exist to test would remove real coverage.

#### G4S2 a faster evolution run and start-up

An evolution run, or the start of a script, takes clearly less time than after S1 and S2.

- status: proposed
- check: user. Read the 10-run median of the `evolution` workload and the import time.

- G4T3 change the solver settings for speed
  - status: proposed
  - priority: 3
  - check: user. Say whether to do this.
  - note: was Tier 3 (a): the physics loop (`mj_step`, 52% of evolution, 99.8% of simulation) is MuJoCo's C code; making it faster means changing timestep, solver or integrator settings, which changes results.
- G4T4 simulate in a world without textures
  - status: proposed
  - priority: 3
  - check: user. Read the 10-run median of the `evolution` workload.
  - note: was Tier 3 (b): dropping the textures from the world used for the actual simulation (the second compile, 19% of evolution) would save about 3 s but changes the rendered pictures and videos, so it is a behaviour change and needs an explicit decision; it also needs a headless option nobody asked for.
- G4T5 import torch only when needed
  - status: proposed
  - priority: 3
  - check: `uv run --locked pytest -q --no-cov tests/unit -k torch_not_imported`
  - note: was Tier 3 (c): lazy import of `torch` (0.88 s of the 2.24 s start-up) is outside the four workloads, which time after the imports; it helps only the start of every script and test run.

### G5 turning-still

`turning_in_place` scores a robot that stands still as 0, so the scores of near-still robots drop. Today it reads a heading from every consecutive pair of path points, so numerical noise scores above zero: the prebuilt gecko with no control scored 21.99 over 5 s, against 92.80 when a sine drove it (the `tasks` notebook, 2026-10-19). The user chose that day to fix it; the threshold is theirs to choose.

- kind: improvement
- status: proposed
- added: 2026-10-19
- check: `uv run --locked pytest -q --no-cov tests/unit/test_simulation -k turning_still`

### G6 lynx-rework

The Lynx arm pipeline (`body_phenotypes/lynx_mjspec/unified_pipeline/`) is used and pinned beyond its own unit tests. The dead-weight sweep of 2026-10-21 found that only its own tests use `evolve.py`, `replay.py`, `plot_from_logs.py` and `common.py` (no example, notebook or doc); the user kept it ("we should probably rework this component"). Its kind and measure are not chosen yet.

- kind: improvement
- status: proposed
- added: 2026-10-21
- check: user. No measure is chosen yet.

### G7 stl-rendering

Videos and pictures of robots show the real printed parts: the STL meshes of `ariel-models` `v2/stl` as visual-only geoms over the box geoms that collide (the user, 2026-10-21: "we should actually use the STL files for realistic rendering whenever we generate videos of the robots"). The meshes are ASCII STL from CATIA (18.4 MB for 7 files) and MuJoCo reads binary STL only, so they need converting; the servo has no mesh there. The meshes must match the module sizes that physical-checks set. Its kind and measure are not chosen yet.

- kind: new behaviour
- status: proposed
- added: 2026-10-21
- check: user. No measure is chosen yet.

### G8 real-world-calibration

MuJoCo parameters are measured from experiments on the real robot modules and written back as quantities with their source: for example film a hinge swinging a known load, or a robot walking, with a camera, fit the simulated parameters (servo armature and friction, contact friction, damping) until the simulation matches the footage, and report the fit (the user, 2026-10-22: "automatic real-world parameter measuring ... a (quite large) feature that would let us calibrate mujoco parameters with some real experiments (via a camera, for example)"). The experiments, the tracking method (markers, pose estimation), which parameters to fit and how a fit is judged are all open; a large goal that will likely split. First use: servo-dynamics' estimated armature (no datasheet value) and the gearbox friction. The fitted values replace estimates.

- kind: new behaviour
- status: proposed
- added: 2026-10-22
- check: user. No measure is chosen yet.

## Current state

On 2026-12-08 `main` is clean and equal to `fork/main` at `04889fca`, with no other local branch on the Mac. The goals that are not in the tree are done (Old records). lynx-rework, stl-rendering and turning-still have no order yet.

The conversion of this file to a plan tree comes first, and it is not finished. The user ran `/zz-0-02-project-plan` for every project on 2026-12-08, one chat per project, and this is ariel's, started by the session `local_8cb7e2cc-7c0a-4007-b95e-a98ff21ee862`. Steps 1 to 3 of "Converting an old PLAN.md" in `~/.claude/skills/zz-0-02-project-plan/SKILL.md` are done on the local branch `convert-plan-tree` (commit "Convert PLAN.md to the plan tree", not pushed). `main` still holds the old file. What is left:

1. Step 4 is done: a subagent compared the old file with this one, and its findings are fixed. The notebook bugs of the 2026-10-22 audit that stand under Old records are fixed in the notebooks.
2. Step 5: show the user the tree and stop until they approve it in words. They have not seen it yet.
3. Step 6: set the subgoals of the approved goals to approved, drop what the user drops, and fix the live instructions that name an old section: CLAUDE.md ("an entry in PLAN.md Known problems", "Failing results are listed in PLAN.md"), DESIGN.md (the examples-revision non-goals, and "PLAN.md Tasks" in the CPG inputs entry) and `tests/functional/body_phenotypes/body_density.ipynb` ("see PLAN.md Known problems"). No scheduled task in `~/.claude/scheduled-tasks` names ariel. Then delete this note, merge, and go on with "Running it again": agree the goals and the task list with the user. Starting a task needs their go.

Constraint from the session that started the chat: other chats are busy on the Mac, so start no timing run without asking.

To list for the user in step 5, as guesses: G1T1 is approved, because the go-ahead of 2026-10-25 says only "plan it next session"; G4 speed-up is proposed, because the old file says both "in progress" and "kind and budget not approved yet"; the kinds of G6, G7 and G8; the priorities of every known problem; the goals had no numbers, so they start at G1, although old commits use G1 to G7 as task labels; the non-goals of approved specs got no task. The tasks that wait for something outside the tree are G0T17, G0T18 and G0T19. Tasks that look not worth doing, for the user to keep or drop: G0T11, G0T15, G0T16, G0T21, G0T23, G0T25, G0T26, G0T28 to G0T33, G3T7, G4T2 and G4T3. The open question on the module specs' physics bugs looks mostly overtaken by physical-checks and servo-dynamics (the double hinge mass, the degrees in the hinge, the joint's range and armature are fixed); the softer robot-to-robot contact and the geom axis were not checked.

How the sessions and clones share this repo, and what the branch `hardware` holds: DESIGN.md Gotchas.

## Baseline

Brownfield. Measured 2026-10-17 after `uv sync --all-groups` (Python 3.12.9, Linux, `uv run --no-sync`):

| Check | Result | Time |
|---|---|---|
| `uv lock --check` | pass | ~2 s |
| `ruff check --no-fix src tests` | fail: 1858 errors; after T6: 1330 (461 auto-fixable); top: ANN001 331, E501 281, W505 105 | <1 s |
| `pyright src tests` (added in T7) | fail: 331 errors | 15 s |
| `ruff format --check src tests` | fail: 51 files would be reformatted, 96 formatted; after T6: 47 and 94; after T8: pass (141 files) | <1 s |
| `mypy src` (strict) | fail: 517 errors in 49 of 102 files; after T4: 262 errors in 44 of 96 files; after T7: 236 in 41; after T14: 186 in 35; after T15a: 185; after T16: 0 (pass) | ~40 s |
| `pytest tests/unit` | 419 passed, 2 collection errors (before T3); after T3: 437 passed, 0 errors | 6.6 s (3 runs: 6.58, 6.59, 6.60) |
| coverage, same run | 5033 statements, 2760 missed (about 45% line coverage; `fail_under` is 100) | with `--cov` ~10 s |

Now (2026-10-19, after mujoco-units): `pytest -q` 1100 run, 1097 passed and 3 warnings in about 26 s, coverage 100%; `ruff format --check .` 209 files clean; `ruff check --no-fix .` 0; `mypy .` 0 errors in 173 files; `pyright src tests` 173 errors (211 before the MuJoCo 3.16.0 upgrade). Before that (2026-10-18, after GS9): `uv lock --check` pass; `pytest -q` 1012 passed in about 39 s wall (229 of them are wiki structure cases; the two process-pool tests take about 15 s); coverage 100% (statements and branches) with the template `pytest.ini`, `fail_under = 100` in `pyproject.toml` too; `ruff check .` 0 findings (ruff 0.17.1); `ruff format --check .` clean (293 files); `mypy .` 0 errors with the template config (53 lines ignored, see Known problems); `pyright src tests` 211 errors; `pre-commit run --all-files` passes.

Now (2026-10-20, after no-overlap): `uv lock --check` pass; `pytest -q` 1222 run, 1219 passed, 3 warnings, coverage 100% (exit 0) in about 58 s; `ruff format --check .` 261 files clean; `ruff check --no-fix .` 0; `mypy .` 0 errors in 213 files; `pyright src tests` 179 errors; `tools/measure_structure.py` 0 imports that skip a package entry point. The OpenGL probe works here now (egl and osmesa OK, glfw fails, osmesa selected).

Speed baseline (goal speed-up, Phase 0, 2026-10-20): machine AMD Ryzen 7 5800 (8 cores, 16 threads), 30 GB, Linux 7.0.0-38-generic, Python 3.12.9, MuJoCo 3.16.0, `uv run --no-sync`, the project's normal install (no separate production profile exists for a Python project). One run of each workload, checked while building the tool (not the baseline): bodies 2.2 s (60 bodies plain and repaired), simulation 0.24 s at 5000 steps (too short, raised to 100000), evolution 16.6 s, tests about 58 s (the last full pytest). Peak memory is about 650 to 680 MiB for every workload, so most of it is the import (MuJoCo, torch, ariel), not the work. First 10-run table (2026-10-20, `tools/benchmark.py --runs 10`, wall median s, smallest to largest, CPU median s, peak MiB): evolution 16.564 (16.482 to 17.681; CPU 16.701; 687), simulation 4.067 (4.003 to 4.176; 4.068; 663), bodies 2.211 (2.203 to 2.232; 2.211; 656), tests 74.356 (72.901 to 76.752; CPU 84.664; 1039). Spreads: simulation 0.17 s (4%), bodies 0.03 s (1%), evolution 1.20 s (7%, one slow outlier; the median is stable), tests 3.9 s (5%). The evolution and tests numbers are from an undisturbed rerun (nothing else running, 2026-10-20); the first run of those two was contaminated by the Stop hook's checks. The `tests` workload is 74 s because the benchmark runs the coverage pytest in a child process; a plain `pytest -q` run in the shell took 58 s the same day, so compare `tests` only with itself.

Wiki baseline (2026-10-18, W1, before the physics-wiki clean-up; throwaway script, `.claude/wiki` only, in brackets with the root `wiki/` pages included): 71 pages (77); 294 `[[wikilinks]]` (310); broken links 2 (5): `[[xmin, xmax]]` (code text, not a link) and `[[MjData.md]]` in `ariel_database.md`; duplicate page names 0; H1 different from the filename 28 (34); `date_ingested` missing 34 (40); `type`, `tags` or `source` missing 1 (7, the root pages use `title`/`authors` frontmatter); 3 logs (root `log.md` 4 entries, `wiki/log.md` 3, `.claude/wiki/log.md` 6). Decision: fix the pages so the structure test can be strict.

Gate baseline (2026-10-18, global-standard, read-only commands from the repo root, config files as they are today): `ruff check --no-fix .` 1675 findings (253 auto-fixable; `src` and `tests` are 0, the rest is `examples/` about 1274, `docs/` 282, `setup.py` 5, others); `ruff format --check .` 41 files would be reformatted (166 already formatted); `mypy .` about 30 errors reported, but that count was wrong: mypy 1.18.2 crashed on `tests/unit/test_ec/test_ea.py` and stopped early; with the crash avoided it reports 572 errors in 47 files (see GS3). With the user's template config (`~/Functions/_rsync/python/mypy.ini`) `mypy src` gives 297 errors in 49 of 99 files: 127 attr-defined, 91 explicit-any (`disallow_any_explicit`), 50 name-defined, 26 no-untyped-call, 2 truthy-bool. The template `ruff.toml` does not load with the pinned ruff 0.14: line 82 uses the rule name `undocumented-public-class`, which this ruff does not know (the standard names ruff 0.17 as the target), so the strict ruff settings cannot be measured until ruff is upgraded (a dependency change, needs approval). The template `pytest.ini` asks for `--cov=src --cov=tests --cov-fail-under=100`; this repo's coverage is 54% with `fail_under = 54` and its `--cov` source is `ariel`.

Structure baseline (2026-10-19, goal restructure; `src/ariel` only unless noted; the script is `tools/measure_structure.py` from commit `0800cfd` on `refactor/restructure`, run from a scratch copy, thresholds 400 lines and 5 imports): 108 files, 18045 lines; 10 files over 400 lines (`john_set.py` 1596, `generators.py` 804, `morphological_descriptor.py` 778, `ea.py` 688, `cppn_neat/genome.py` 624, `tree/operators.py` 595, `na_cpg.py` 527, `archive.py` 505, `_base_world.py` 438, `simple_cpg.py` 418); 4 modules importing more than 5 others (`cppn_decoding.py` 10, `simulation/environments/__init__.py` 9, `simulators/mujoco/__main__.py` 7, `ec/__init__.py` 6); 39 imports that skip a package entry point (simulation to parameters 11, simulation to utils 10, ec to body_phenotypes 9, ec to simulation 3, utils to parameters 2, others 4). `tests`: 8 files over 400 lines (`test_ea.py` 607, `test_operators.py` 548, `test_decoders.py` 534, `test_archive.py` 493, `test_pipeline.py` 477, `test_gl_backend.py` 457, `test_cppn_genome.py` 437, `test_na_cpg.py` 408). The whole repo has 33 files over 400 lines because `examples/` adds 12 and others 3; examples are out of scope. Duplication (`npx jscpd@5.4.1 --min-lines 8 src tests`, 25 ms, one run, deterministic): src 4.64% (834 lines, 44 clones), src and tests 3.11% (883 lines, 48 clones). `na_cpg_beta.py` and `na_cpg_norm.py`, dead code in the other session's baseline, no longer exist on `main`.

Examples baseline (2026-10-22, goal examples-revision, `main` at `b5f6f14`; throwaway harness in the session scratchpad: each script run once as `__main__` in its own empty temporary folder with `MUJOCO_GL=egl`, `mujoco.viewer.launch` and `launch_passive`, `plt.show` and `input` stubbed, the smallest values of the options each script already declares (`--budget 1`, `--pop 2`, `--dur 1`, `--workers 1` and the like), 180 s limit, 4 at once): 18 of 34 exit 0, 16 fail, 231 s summed wall time (slowest `re_book/3_body_brain_lr` 49 s, which has no options; `c_genotypes/4` 24 s; `parallel_robot_eval` 17 s; most others 2 to 15 s). Failures: `DATA.mkdir()` without `parents=True`, so the script crashes wherever `__data__` does not exist yet (8: `a_mujoco/2_video_recorder`, `b_robots/_graph_to_robot`, `_robogen_build`, `_terrains`, `z_ec_course/A2_template_cpg`, `A3_template`, `A3_template_jack`, `A3_plot_function`); `IndexError` at `traj[start_idx]` in `c_genotypes/2` and `re_book/2` because `--dur 1` is shorter than the fitness function's settling delay (the harness's setting, but the scripts should refuse it with a message); `A2_template` plots an empty trajectory (the stub ended its viewer loop before the first step); `re_book/1_brain_evolution_multithreaded` raises `EGLError: EGL_NOT_INITIALIZED` in `eglDestroyContext` at exit; `A3_competition_tester` imports `A3_plot_function` as a top-level module, which works only when run from its own folder; `simulate_from_db` and `runner_best_individual` need `--db_path`, `--morphology` and `--brain`, and `plot_fit_per_gen` a database, from an earlier run. Duplication (`npx --yes jscpd@5.4.1 --min-lines 8 --min-tokens 70 examples`, deterministic): 84 clones, 2,341 of 11,905 lines (19.66%), against 4.64% in `src`.

## Open questions

- cpg-steering's measure says "better than unsteered `PhaseCPG`", which a gait meets by standing still (0.300 against 0.527 m in the first run). Proposed instead: mean test distance below standing still, 0.300 m, with paths that turn towards B after the jump. (The second run used a 1 m circle, where standing still scores 1.000 m.)
- Joint and floor-force feedback in the CPGs: the simulated robot uses only sensors the real one has (the user, 2026-10-23), so the feedback in `AdaptiveHopfCPG` (angle), `TegotaeCPG` and `LearnableTegotaeCPG` (floor force) is simulation-only, yet the four slow CPG notebooks still feed both. Drop it, relabel it, or leave it?
- speed-up (G4): is the goal approved, with what budget, and may pytest-xdist be added ("not yet" on 2026-10-20)?
- Em dashes in `.claude/` (the 2026-10-22 audit, F3): 83 tracked files there contain em dashes, all of them the hand-written developer and user docs and the generated wiki; the rule "no em dashes in repo files" says replace them, but `.claude/wiki/` is regenerated by `/ingest` and the dev docs were written by others. Waiting for the user: replace them, exempt `.claude/`, or leave the audit listing it as minor.
- module-variation (raised by the user 2026-10-21: "a mode in which the generated module's weight and dimensions are sampled from a distribution rather than always the mean"): proposed as its own goal after physical-checks, not yet confirmed. The workbook holds every weighing (100 red bricks, 24 servos in three cable lengths, 8 cores, the hinge plastics), so masses can be drawn per module from a normal with the measured mean and spread, cut off at the measured minimum and maximum (spread about 1.4% for a brick, 0.5 to 1% for hinge parts, 0.7% for a bare core); a hinge drawn part by part; sizes have no measured spread, so a tolerance would come from the user. Sketch: a frozen `Variation` record (`seed`, `size_tolerance` as a length, default zero) passed to `construct_mjspec_from_graph`, the drawn values recorded in `CoreModule.graph` so a saved robot rebuilds with the same masses. Next step: ask the user whether to add it as a draft goal.
- Physics bugs in the robogen-lite module specs (found 2026-10-17 while reviewing `origin/physics-dev-self-contact-fix`, commit `4e6dd8d` on `ci-group/ariel`, by JohnGrigoriadis and AndrzejSzczepura; `SELF_CONTACT_PHYSICS_FIX.md` on that branch has the write-up). Their branch fixed, in broad terms: hinge wrapper bodies carried the stator and rotor mass a second time (every hinge weighed double); module `MjSpec`s were left in MuJoCo's default degrees while ARIEL works in radians, so angle-valued fields such as joint range were misread; the brick and core geom position read the wrong axis of the dimensions (correct only for a cube); the servo joint had no range, armature, damping or friction loss and the actuator had no force range; and robot-to-robot contact got a softer `solref` (14 ms) than floor contact, to stop flush-pose bodies (centipede, gecko) from being ejected during active gaits (0 explosions in 15600 trials, by their report). The user will design our own fix and does not want theirs merged. It changes simulation behaviour, so it needs its own goal, spec and approval via `/zz-project-plan`; nothing in `src/` was changed. I did not run their code.

## Old records

The text of finished work as it stood before PLAN.md became a tree on 2026-12-08. "Tasks", "Known problems" and "Goals" in it mean the sections of the old file.

### Goals table, finished goals

| Name | Goal | Kind | Success measure | Status | Added |
|---|---|---|---|---|---|
| test-env-green | All unit tests can be collected and pass | improvement | done 2026-10-17: commits matching `git log --grep '^T3:'`; pytest 419 passed + 2 collection errors -> 437 passed, 0 errors | done | 2026-10-17 |
| dashboards-out | Move the dashboards off `main` into a `feature-dashboard` branch | improvement | done 2026-10-17: commits matching `git log --grep '^T[45]:'`; measure: dashboard dir gone from main, branch holds it, pytest 437 passed unchanged | done | 2026-10-17 |
| repo-hygiene | Remove the broken entry point, the stray file and the stale docs | improvement | done 2026-10-17: commits matching `git log --grep '^T[126]:'` and the housekeeping merges; console script, `generators copy.py`, placeholder docstrings (18 files to 0) and stale dev-doc claims fixed. Left: nox session names in root and docs CONTRIBUTING.md (see Known problems) | done | 2026-10-17 |
| lint-types-policy | Settle the ruff, mypy, pyright and pre-commit policy, then make `src` and `tests` meet it | improvement | done 2026-10-17: commits matching `git log --grep '^T\(7\|8\|9\|1[0-8]\)'`; ruff 1330 -> 0, format 47 files -> clean, mypy 262 -> 0 (94 lines ignored as known bugs), pytest 437 passed, pre-commit passes, CI workflow added; pyright 331 -> 210 (informational) | done | 2026-10-17 |
| gl-autodetect | ARIEL never crashes because the user's OpenGL backend is unsuitable | new behaviour | done 2026-10-17: commits matching `git log --grep '^G[1-4]:'`; 8 acceptance criteria met by 45 new tests (pytest 437 -> 482); success path (a backend that works) and Windows/macOS not run, see Known problems | done | 2026-10-17 |
| physics-wiki | One tidy wiki in `.claude/wiki/`: first clean up and sort what is there, then ingest the MuJoCo, astropy (units, quantities) and pydantic (validation, settings) docs with `/ingest` | new behaviour | (1) The root `wiki/` is merged into `.claude/wiki/` (5 ARIEL pages, log folded into `log.md`) and root `wiki/` is gone, with its Obsidian state git-ignored; (2) `.claude/wiki/` is sorted into topic subfolders (`mujoco/`, `mjx/`, `cma-es/`, `nevergrad/`, `ariel/`, plus the new `astropy/`, `pydantic/`), `SCHEMA.md` and the ingest skill paths updated, no broken `[[wikilink]]`; (3) the old MuJoCo pages and the 12 `Source - ...` pages that the new ingest replaces are removed only after the new pages cover them; (4) every page of the three doc sets is ingested and listed in the index; (5) `/query` answers 5 test questions with a page cited (e.g. the unit of `mjOption` timestep, converting a `Quantity` to SI floats, how `BaseSettings` reads environment variables) | done 2026-10-19 (W1-W9; W8 refreshed in place, nothing deleted) | 2026-10-18 |
| mujoco-units | A script in `ariel.simulators.mujoco` generates the MuJoCo settings from a few physical-scale seeds given as astropy quantities; every world starts from them; the script prints the values that differ from MuJoCo's defaults | new behaviour (physics changes, intended) | done 2026-10-19 (tasks MU1-MU10): commits matching `git log --grep '^MU[0-9]'` on branch `mujoco-units`; MuJoCo 3.8.0 to 3.16.0; 156 settings, 21 differ from MuJoCo's defaults with the default seeds, timestep 2.5 ms; generated `docs/source/mujoco_parameters.md` with a staleness test; pytest 1100 run, coverage 100%; the file written holds the differences only (DESIGN.md Decisions) | done | 2026-10-18 |
| global-standard | Bring the whole repo (src, tests, docs, examples, notebooks) to the global Python standard that the user's Stop hook enforces | improvement | `uv run --locked ruff format --check`, `ruff check --no-fix`, `mypy .` and `pytest` with a coverage floor of 100 all pass from the repo root, with `mypy.ini`, `ruff.toml` and `pytest.ini` carrying the standard's settings (`disallow_any_explicit`, `pydantic.mypy` plugin, banned-api table, `--cov-fail-under=100`) and no new ignores | approved 2026-10-18; done 2026-10-18 (GS1-GS6, GS8, GS9; GS7 dropped); coverage 54% to 100%; commits on `main` after `fork/main` at `fc01c61` | 2026-10-18 |
| cppn-working | Fix the CPPN and tree genome bugs pinned by tests so the genome pipeline works | improvement (behaviour changes, approved by the user) | done 2026-10-19 (tasks C1-C3): commits matching `git log --grep '^C[1-3]:'`; `Genome.crossover` keeps every gene of the fitter parent on 1000 pairs per mode, 992 of 1000 tree crossovers give a changed child and all children validate, `save_genome` round-trips; pytest 1153 to 1154 run, coverage 100%; numbers in DESIGN.md Results | done | 2026-10-19 |
| physics-bugs | Fix the world and measure bugs pinned by tests | improvement (behaviour changes, each approved) | done 2026-10-19 (tasks P1-P4): commits matching `git log --grep '^P[1-4]:'` on branch `physics-bugs`; `mujoco_config` argument removed, one green floor for every world, `ValueError` for a bad edge, symmetry counts the outer layer; pytest 1149 run, coverage 100%; the real-render check of the floors is in the last task (Lenovo) | done | 2026-10-19 |
| restructure | Restructure `src/ariel` and `tests` so one feature can be understood with a few files in context; behaviour unchanged | improvement (behaviour unchanged) | done 2026-10-19 (tasks R1-R5, R2d): commits matching `git log --grep '^R[0-9]'` on branch `restructure`; `src` files over 400 lines 10 to 5, deep imports 39 to 0, duplication 4.64% to 3.31%, tests 1097 to 1125 run, coverage 100%; numbers and the changed target in DESIGN.md Results | done | 2026-10-19 |
| functional-notebooks | Every feature area has a functional notebook in `tests/functional/` (visual, tutorial-like, runnable top to bottom), and one command runs them all and reports pass or fail per notebook | new behaviour (tests and docs) | done 2026-10-19 (tasks N1-N15): commits matching `git log --grep '^N[0-9]'` on branch `functional-notebooks`; `tools/run_notebooks.py` with file arguments, `--slow`, `--timeout`, `--save`; 17 notebooks, 14 PASS, 3 SKIP (no OpenGL), 0 FAIL; the coverage table in `tests/functional/README.md` has 18 areas, 14 with a notebook, checked by a unit test; pre-commit hooks at commit and push; numbers in DESIGN.md Results | done | 2026-10-19 |
| no-overlap | Repair self-overlap in robot bodies by pruning, at the phenotype level (when a graph becomes a robot), with Trimesh doing the collision detection | new behaviour (opt-in; bodies that do not overlap stay identical) | done 2026-10-19 (tasks O1-O6): commits matching `git log --grep '^O[1-6]:'` on branch `no-overlap`; `construct_mjspec_from_graph(graph, repair_overlaps=True)`; overlapping bodies before and after 30, 51, 32 and 0, 0, 0 of 60 (MuJoCo count, `tools/measure_overlap.py`); XML identical for clean bodies; repair 10.3, 31.4, 11.6 ms per body (target 20 ms, not a pass or fail); numbers in DESIGN.md Results | done | 2026-10-19 |
| geometry-measures | `MorphologicalMeasures(robot)` measures the built robot: size, coverage, proportion, `is_2d` and symmetry from the MuJoCo geometry in metres, counts from `CoreModule.graph`; `MorphologicalGrid` removed | new behaviour (measure values change, intended) | done 2026-10-21 (tasks M1-M6): commits matching `git log --grep '^M[1-6]:'` on branch `geometry-measures`; all seven criteria met (tests in `test_morphological_geometry.py`, `test_morphological_descriptor.py`, `test_morphological_golden.py`, `test_body_graph.py`, `test_rest_pose.py`); 0.20 to 2.44 ms per body; DESIGN.md Results | done | 2026-10-20 |
| types-zero | pyright and ty report 0 on everything they check, and the 52 known-bug ignores are gone (was pyright-zero; widened 2026-10-21) | improvement (behaviour unchanged; a fix that would change behaviour stops for the user's approval) | (1) `uv run --locked ty check` reports 0 (src, tests, the functional notebooks, tools; not docs or examples); (2) `uv run --no-sync pyright src tests tools` reports 0, with the stubs from CLAUDE.md, Library stubs; (3) no `# type: ignore[...]  # known bug` line is left (52 in 19 files today); all are typing fixes, pinned by the existing tests; (4) loose stubs get a typed `cast` at the call site; (5) tests that break types on purpose are rewritten, no ignores; an ignore only for a genuine checker mistake, listed in DESIGN.md Gotchas and counted; (6) ruff, mypy and pytest pass, coverage 100%, golden values unchanged. Baseline 2026-10-21: ty 401, pyright 44. Spec in DESIGN.md Specs. Before physical-checks (user's choice 2026-10-21) | done 2026-10-21 (tasks Z1-Z9): commits matching `git log --grep '^Z[1-9]:'` on branch `types-zero`; ty 401 to 0, pyright 44 to 0, known-bug lines 53 to 0; 30 reasoned ignores left (DESIGN.md Gotchas); DESIGN.md Results | done | 2026-10-19 |
| physical-checks | No MuJoCo model is compiled in ARIEL without a physical-quantity check: robot parts and world settings are astropy quantities checked for their unit, and every compiled model is checked for plausible sizes | new behaviour (wrong units now raise; odd sizes warn) | done 2026-10-22: PC1-PC7, commits `ce0459d` to the PC7 close (`git log --grep '^PC[1-7]'`); the goal's record as approved (measure, the user's answers, the measured parts), the spec and decisions D1-D5 in DESIGN.md Specs and Decisions, each task's numbers in DESIGN.md Results | done | 2026-10-21 |
| servo-dynamics | Every hinge in simulation behaves like the DSS-M15 at 6 V: torque capped at its stall torque, speed following its motor's torque-speed line, travel limited to plus and minus 90 degrees, stiff position control and an estimated gearbox inertia, all read from `ariel.parameters.DSSM15` and one servo-settings record | new behaviour (gaits, fitness values, XML hashes and the CPG notebooks' saved results change) | done 2026-10-22: SD1-SD5, commits `5058316` to the SD5 close (`git log --grep '^SD[1-5]'`); the measured acceptance tests as approved moved to DESIGN.md Specs (servo-dynamics), each task's numbers in DESIGN.md Results | done | 2026-10-21 |
| notebook-folders | Group the functional notebooks in `tests/functional/` into package folders, give every section of every one closing checks, and fix the bugs the 2026-10-22 notebook audit found in them | improvement (library behaviour unchanged) | done 2026-10-23: commits `aa10082` to `938dab9` (NF1-NF7), the four CPG reruns in parallelism P3 and P4 (`1c3f978`); all 26 notebooks sit in their package's folder (`external_libs` at the top; 22 before the move, `utils` folded into `sim_environments` by the user's choice, 4 added by other goals); every `##` section of every one ends with `assert` lines (17 notebooks broke the rule at the start); the five audit bugs are fixed with checks (DESIGN.md Results) | done | 2026-10-22 |
| examples-revision | Make every script in `examples/` run against the current API and check it at every push | improvement (library behaviour unchanged) | done 2026-10-22: commits `db65d4c` to `a783cd5` (ER1-ER9); `tools/run_examples.py` passes all 32 scripts in 1 min 24 s at pre-push and in CI (18 of 34 files ran at the baseline); duplicated lines in `examples/` 19.66% to 17.71% (DESIGN.md Results) | done | 2026-10-21 |
| cpg-variants | A `controllers/cpg` package inside ariel with several CPG models from the papers the user gave (Righetti and Ijspeert 2006 and 2008, Ijspeert 2008 review, Raj and Kos 2026, NA-CPG, and Tegotae: Herneth et al. 2023), a notebook testing the properties of each, and a notebook comparing them on gecko locomotion | new behaviour (CPG clock and `SimpleCPG` removal approved by the user 2026-10-21) | done 2026-10-21 on branch `cpg-variants`: seven models in `src/ariel/simulation/controllers/cpg/`, 171 controller tests at 100% coverage, `cpg_properties` passes (about 14 s), `cpg_locomotion` (slow, about 18 minutes) passes, result in DESIGN.md Results (2026-10-22 row) | done | 2026-10-21 |
| cpg-initialisation | Find out whether the distribution the starting CPG parameters are drawn from decides whether an evolutionary search finds a gecko gait | new behaviour (two slow notebooks, `cpg_initialisation` and `cpg_initialisation_search`; `tests/functional/cpg.ipynb` deleted) | done 2026-10-22 (branch `cpg-initialisation`): measure met, distance walked per scheme without search (part 1) and after 100-trial searches from each scheme, 3 seeds (part 2); results and conclusions in DESIGN.md Results and in the notebooks | done | 2026-10-22 |
| cpg-knobs | Understand what each CPG knob does: search every CPG's gait together with the constants its constructor fixes (coupling, settling speed, `epsilon`, SwingStance's `beta` and `steepness`), then move one knob at a time from each winner (the user, 2026-10-23: "a notebook that does a search over ALL parameters and hyper-parameters, for sake of understanding what they do") | new behaviour (one slow notebook, `tests/functional/simulation/cpg_knobs.ipynb`, and `knob_trial` in `gecko_trials.py`; library unchanged) | done 2026-10-24: run overnight, 4 h 11 min, 105,000 trials; conclusions in the notebook and DESIGN.md Results ("what each CPG knob does"); the user's choices: walk + turn + servo score, all seven CPGs, 3 seeds |
| parallelism | Remove Ray from ARIEL and choose one way to evaluate robots in parallel, used by the library, the docs and the slow notebooks | improvement | done 2026-10-23: `cpg_locomotion` 3 min 10 s on 16 workers against 19 min 52 s serially, every printed number the same; the four slow CPG notebooks about 3 h 22 min to about 29 min; no `ray` or `evotorch` in `uv.lock` (238 to 232 packages); commits matching `git log --grep '^P[1-7]:'` | done | 2026-10-22 |
| sims-genotype | A body genotype after Karl Sims (1994): a directed graph of module templates whose connections may loop back, so one node can stand for a repeated chain (a spine, a leg of five bricks) and a reflection flag can stand for a mirrored pair of limbs. It unfolds into the tree graph `construct_mjspec_from_graph` already takes, so the constructor, overlap repair and the `body_density` notebook work on it unchanged. Body only: Sims's sizes, joint types, free attach points and per-part neural circuits are left out (the user, 2026-10-22, after the `body_density` notebook showed lopsided random bodies) | new behaviour (a new genotype; nothing existing changes) | done 2026-10-23: G1-G7 on `main` (`git log --grep '^G[1-7]:'`), every measure met, results in DESIGN.md Results. Measure: (1) 1000 random genotypes unfold into graphs that build without error; (2) in `body_density`, its core faces are used as evenly as the tree genome's (max/min at most 1.2) with `random_genome(..., mirror=False)`, and with mirroring on, the faces of each opposite pair within 10% of each other (LEFT and RIGHT, FRONT and BACK, and since the core regained them on 2026-10-23, TOP and BOTTOM) (changed by the user 2026-10-23: mirrored twins grow only on the sides, so with mirroring the sides are used more by design; 1.06 off and 1.45 on, LEFT 737 and RIGHT 733, FRONT 556 and BACK 509 per 1000, measured with the G4 generator); (3) a genotype with a reflected connection builds a body whose top view is its own mirror image; (4) save and load round-trip, Hypothesis property tests for unfolding and loading, coverage 100%; (5) a functional notebook. Size estimate: about 1,000 lines in `src` and as many in tests, like the tree genome (1,029). Tasks G1-G7 in Tasks | done | 2026-10-22 |

### Current state, old

Phase (2026-10-22): nineteen goals are done (Goals table), examples-revision the latest. Active: cpg-steering (the CPG session) and speed-up (S1 and S2 done; S3, pytest-xdist, waits for the user: "not yet" on 2026-10-20, a new dependency that needs approval by name, source and size; the goal also lacks its done entry). Drafts, in the order approved by the user on 2026-10-21: examples-revision is done, the first of three goals the user split it into on 2026-10-22 (order approved by the user 2026-10-22: examples-revision first, then notebook-folders once the CPG session's branch `cpg-initialisation` is merged (started 2026-10-22; it adds `cpg_initialisation.ipynb` and `cpg_initialisation_search.ipynb`, about two hours of runs, deletes `cpg.ipynb` and edits `tests/functional/README.md`, so moving the notebooks before then would conflict), then docs-notebooks); lynx-rework, stl-rendering and turning-still have no order yet. robot-pictures is approved but nothing in it starts (the user answered "Not yet" on 2026-10-20 to V1-V6). The `hardware` branch lint (57 findings) comes last, once the work on `main` is done.

Next (this session): goal notebook-folders is done (2026-10-23, commits `aa10082` to `938dab9`, plus the CPG reruns of goal parallelism); the next goal in the order the user approved is docs-notebooks, which still needs its spec and task list through /zz-02-project-plan (only the user starts that skill). The branch `notebook-folders` and its worktree `/home/jmdm/projects/ariel-plan` are merged into `main` and can go, with the user's say-so. `main` was pushed to `fork` at `1c3f978` on 2026-10-23 with the user's say-so: the pre-push hooks ran first in the worktree on that commit (466 s, all passed), then `git push --no-verify fork 1c3f978:refs/heads/main`, because a plain push timed out (DESIGN.md Gotchas). The new `cpg_locomotion` gaits of the DSS-M15 run (2026-10-22, 04:17) are in the git-ignored `tests/functional/__data__/cpg_locomotion_dss_m15/` of the main checkout.

Waiting on the user: the cpg-steering measure (Tasks, cpg-steering); for goal parallelism (done): copying the runner's `kernel_environment` change into the template `~/Functions/_rsync/python/tools/run_notebooks.py`, and a first run of `simulation/parallel_timing` on the Mac (the spawn pool has only run on this Linux machine); pushing `main` to `fork` (on 2026-10-25 `main` is ahead of `fork/main` at `8fd9504f` by the notes commits `98ea0229` and after, which wait for the user's say-so to push; `8fd9504f` was pushed by another session on 2026-10-24; before that last pushed 2026-10-23 at `1c3f978` with the user's say-so, Next above; before that 2026-10-22, after the push-stage fix in DESIGN.md Gotchas; `git rev-list --count fork/main..main` gives the unpushed commits; pushes wait for the user's say-so each time); S3 above; module-variation (Open questions); the CI and template drift the audit lists (the user chose "Change nothing" on 2026-10-20 for the config differences from the templates and `tools/compress_images.py`, and declined pinning the CI actions by SHA, so each audit lists them again as minor); the runner template drift (Known problems).

Sessions and clones: other sessions of the user work in worktrees beside the main checkout and fast-forward `main` themselves; their Stop gates run on the shared checkout and report half-done edits as failures; only the committed tips count. A peer session's message that relays the user's approval of a library behaviour change is confirmed with the user in this session before acting. `~/Documents/projects/code/2xx_libs/201_seachange` (the same path on both machines) is a separate repo made on 2026-10-21 from a copy of `ariel.ec` (EA engine, generators, optimizers), worked on by the session "lenovo - seachange"; it sends fixes it makes there to port here. The Mac clone (`~/Documents/projects/code/2xx_libs/205_ariel`, the same path as here) is used by the user beside this Linux clone and pushes to `fork` too (for example `62e2bfd`), so fetch `fork` and rebase onto it before pushing; `.typings/` must be generated on each machine, and before any type work if it is missing (CLAUDE.md, Library stubs).

Git: local branches `main`, `feature-dashboard` and `hardware` (both also on `fork`), `body-density` and `body-density-repair` (another session's, merged into `main`), no CPG session branch (on 2026-10-25 `notes-whats-next`, `notes-sensor-rule` and `notes-controllability` were deleted with the user's say-so; `notes-controllability-grid`, `notes-robustness` and `cpg-knobs`, with its worktree `/home/jmdm/projects/ariel-knobs`, were gone by then, deleted in another session; `cpg-steering`, `cpg-steering-retry`, `cpg-initialisation` and `notes-cpg-feedback`, all merged, were deleted with the user's say-so on 2026-10-23); the parallelism session's `parallelism` and its worktree `.claude/worktrees/sweet-haslett-17636a`, and this session's `notebook-folders` (the merged `examples-revision` renamed, worktree `/home/jmdm/projects/ariel-plan`), were gone on 2026-10-25 (`git worktree list` shows only the main checkout; `main` was rebased onto `fork/main` on 2026-10-24 by another session, pushed, and on 2026-10-25 fast-forwarded to `fork/main` at `8fd9504f`; the notes commits since then are not pushed); earlier for `notebook-folders`: `plan-examples`, merged, was deleted by this session on 2026-10-22 without asking, as `git branch -d` after its merge: a slip against the say-so rule). Deleted with the user's say-so on 2026-10-22, all merged: `physical-checks`, `video-timestep`, `plan-calibration`, `servo-dynamics`, `push-hook` and `notes-compact` (this session's), and `cpg-videos`, `notes-steering-next`, `plan-branch-deleted` and `tegotae-indent` (the CPG session's, already gone when asked) (`cpg-variants` was merged and deleted on 2026-10-22; `audit-fixes`, the 2026-10-22 audit fixes, was merged, pushed and deleted with its worktree, with the user's say-so). `plan-physical-checks` and `notes-push6`, both merged, were deleted by this session on 2026-10-21 without the user's say-so, by mistake; the user chose to leave them deleted. `origin/main` (`ci-group/ariel`) is untouched and far behind `main` (linear history; its 20 merge commits are upstream's).

Next (2026-10-22): goal cpg-variants is merged into `main` (fast-forward, 2026-10-22; not pushed), and so are two follow-ups: `cpg_locomotion` keeps each CPG's best parameters and a video of its best gait (`a720775`), and two docs notebooks pass `angle_limits` to `NaCPG` (`756c48e`). The user settled cpg-steering's two open points on 2026-10-22 (R = 0.3 m, one `set_input(u)`; Tasks), and the inputs are built on branch `cpg-steering` (one route per entry of `u`, DESIGN.md Decisions), so the moving-target notebook `cpg_steering` ran once without showing steering (DESIGN.md Results); its second run on the DSS-M15 hinge (branch `cpg-steering-retry`, merged) shows partial steering (DESIGN.md Results); goal cpg-initialisation is done and merged (`5322fdf`, 2026-10-23; two notebooks, `cpg.ipynb` deleted; DESIGN.md Results). On 2026-10-23 the user asked why steering is so weak; the CPG session's diagnosis and proposed next step are in Tasks (cpg-steering, "Diagnosis"): the controllability check ran on 2026-10-23 (Tasks, cpg-steering, Diagnosis; DESIGN.md Results), and the single next CPG step is a third steering run with the bearing measured from each gait's walking direction, steering only the gaits that can turn (the user's go-ahead, 2026-10-25: plan it next session, from HopfCPG seed 2 and PhaseCPG seed 2, with a stronger servo penalty; about 1 h of work and 10 min of run); goal cpg-knobs (2026-10-24, DESIGN.md Results) found turnable gaits for every CPG with a score that rewards turning (10 to 18 deg/s, HopfCPG seed 2 also walking 3.75 m in 10 s), so that run could start from its winners (saved in `tests/functional/simulation/__data__/cpg_knobs/best.json` of the worktree `/home/jmdm/projects/ariel-knobs`, git-ignored) instead of the straight gaits; the robustness check of 2026-10-24 (DESIGN.md Results) found the two best winners, HopfCPG seed 2 and PhaseCPG seed 2, keep about 0.9 of their distance and 0.75 to 1.0 of their turning under 10 to 20% changes of start angles, friction, masses and servos, while the Tegotae winners and NaCPG seed 1 break, so the steering run should start from those two (the winners are also copied to `__data__/cpg_knobs_videos/best.json` in the main checkout, with videos of each CPG's best) (the check itself did not touch `tests/functional/`) (that folder belongs to goal notebook-folders until NF7 is done; NF7 adds checks and a run-time line to the four slow CPG notebooks, and parallelism P3 and P4 rerun them on a process pool). PC6 part 2 rewrote the compile calls left in the cpg-variants files and added the architecture test (2026-10-22). The side session's save run (every tracked notebook not run on 2026-10-22, skipping `cpg.ipynb`, `vector_docs`, `cpg_properties` and `cpg_locomotion`) was merged into `main` as `3f34832` (its branch `notebooks-rerun` and worktree `/home/jmdm/projects/ariel-notebooks` are gone): 24 notebooks passed and were saved, 8 docs notebooks failed, and 6 still fail after the `hard_bounds` fix (Known problems, notebook audit).

### Tasks, finished

#### Goal notebook-folders: done 2026-10-23 (NF1-NF7, commits `aa10082` to `938dab9`, DESIGN.md Results)

Tier 3 (not planned): shrinking the large notebooks; the docs notebooks (goal docs-notebooks). Left for the user: the template `~/Functions/_rsync/python/tools/run_notebooks.py` still lists only the notebooks at the top of `tests/functional` (line 396); the repo's copy uses `found = sorted(path for path in (root / NOTEBOOK_DIR).rglob("*.ipynb") if ".ipynb_checkpoints" not in path.parts)`, not edited there because the template is the user's file and has drifted from this repo's copy in other ways (Known problems).

#### Goal examples-revision: done 2026-10-22 (ER1-ER9, commits `db65d4c` to `a783cd5`, DESIGN.md Results)

Tier 3 (not planned): ruff and mypy over `examples/` (a non-goal by the user's choice; 1,274 ruff findings there on 2026-10-18); merging the pairs the user kept apart; moving `evotorch` out of the runtime dependencies (done in goal parallelism P5, 2026-10-23, by porting the plain script to nevergrad); OSMesa on the CI runner (only if the user asks, ER6).

#### Goal servo-dynamics: done 2026-10-22 (SD1-SD5, DESIGN.md Results)

Tier 3 (not planned; the spec's non-goals): the Lynx arm's servos; gearbox friction and backlash (left to real-world-calibration); current draw, battery and voltage sag; PWM deadband and timing; a 7.2 V switch beyond the `voltage` field SD1 already offers.

Areas without tests that pin behaviour today: nothing tests the hinge's dynamics (only its masses, sizes and the XML hashes), so SD2's tests are the first; gaits and fitness values have no golden at all (the examples' Known problems entry), so their change is reported, not checked.

#### Goal physical-checks: done 2026-10-22 (PC1-PC7, DESIGN.md Results)

Tier 3 (not executed; the spec's non-goals): servo dynamics (the draft goal servo-dynamics, next); module-variation (an idea, see Open questions) and stl-rendering (a draft goal); revising the examples and notebooks beyond their compile calls (the draft goal examples-revision); spreading the cable mass (left out: at most about 10 g, within the spread of the weighed bricks; the user agreed 2026-10-21).

Goals physics-wiki, mujoco-units and global-standard are approved; the physics-wiki spec is in DESIGN.md and its tasks W1-W4 and (after fetch lists) W5-W9 were approved on 2026-10-18. mujoco-units has no tasks yet: its spec waits for the user's decisions on the formula chain and constants (Open questions); global-standard's spec and tasks are below (GS8 open). Finished (see DESIGN.md Results for the numbers): T1-T6 (goals test-env-green, dashboards-out, repo-hygiene) T7-T18 plus T15a-c (goal lint-types-policy), and G1-G4 (goal gl-autodetect).

#### Goals cpg-steering and cpg-initialisation: drafts (the user, 2026-10-22, in a side session forked from the CPG session; handed to the CPG session "lenovo - ariel (CPG)", which starts them after `cpg-variants` is merged and confirms the details with the user first)

cpg-initialisation, as decided by the user on 2026-10-22 (done 2026-10-22: built as described below with the changes in DESIGN.md Decisions, the cpg-initialisation notebooks; results in DESIGN.md Results):
- A separate slow notebook `cpg_initialisation`, so `cpg_locomotion` does not double in length.
- Four schemes: (a) each model's current `PARAMETER_RANGES`; (b) narrower hand-picked ranges, for example 0.5 to 1.5 Hz and amplitudes up to pi/4; (c) ranges the servo can follow: a joint at f Hz and amplitude A needs a peak speed of 2 pi f A, which must stay under the DSS-M15's 5.8 rad/s at 6 V (`ariel.parameters.DSSM15`, or the no-load speed in SD1's `ServoSettings`), so at 2 Hz A <= 0.46 rad; (d) searched distributions, the idea of `tests/functional/cpg.ipynb` the user wants kept: each parameter group drawn from a scaled beta distribution (shape a, b and range c to d, `BetaParams` and `scaled_beta` in `cpg/_base.py`; that notebook also flips the sign of a random half of the draws, `negative_reflect`), with nevergrad searching a, b, c, d per group by how far random draws from the distribution walk, then scored like the others.
- Part 1: 100 random draws per scheme per CPG, no search; the distribution of distance walked and the share of draws that move more than 0.05 m (2,800 trials for four schemes, plus the search of scheme (d); time it before running). Part 2: CMA-ES seeded from each scheme (initial mean drawn from the scheme, step size from its width), same budget and seeds, for all seven CPGs (the user's choice), and both ways (the user's choice): the scheme only sets the start (the search may roam the current ranges) and the scheme also bounds the search. That is about 41 to 61 minutes per way for three schemes at today's 0.26 to 0.39 s per trial, so well over an hour in total: estimate it after SD2 and tell the user before starting; split it into two notebooks if one is too long.
- Override the ranges by subclassing inside the notebook, not with a new constructor option.
- It replaces the one useful idea of `tests/functional/cpg.ipynb`, which is deleted in the commit that adds `cpg_initialisation` (the user confirmed 2026-10-22, asking that its distribution search be kept: scheme (d) above): that notebook tunes NA-CPG internals (the beta shapes, `alpha`, `dt`, the constraint polynomial, the start state) towards an unexplained curvature constant (`0.0002974789730298905`) with a budget of 4 and no asserts, and `cpg_properties` covers its useful content. Drop it from the `simulation/controllers` row of `tests/functional/README.md` in the same commit.

#### Goal sims-genotype: done 2026-10-23 (the user, 2026-10-22: "write the body-only Sims genotype up as a draft goal"; on the brains: "I just want his bodies")

Body only. The bodies it makes are ordinary ARIEL bodies, so the existing CPG controllers drive them as they drive any other body (they are wired from the body's hinges). Sims's per-part neural circuits, sensors and global neurons are not part of this goal.

The genotype, as proposed. A node holds a module type (BRICK or HINGE; the core is the fixed root), a rotation and a copy limit: how many copies of the node may appear in a row along one chain. A connection holds a parent node, a child node, a face of the parent, a reflection flag and a terminal-only flag (the connection applies only at the last repeat of a chain, so a chain of bricks can end in a hinge). Unfolding starts at the core, follows every connection and makes one module per visit, counting repeats per node, until the chains end or the module budget (30, as the other decoders) is spent. The result is the usual tree graph: `type` and `rotation` on nodes, `face` on edges.

Example. Node A (BRICK, copy limit 3) has a connection to itself on FRONT; the core connects to A on LEFT with reflection on. Unfolded: three bricks in a row off the core's LEFT face and, mirrored, three off its RIGHT face. Seven modules from a genotype of two nodes.

Decisions (the user, 2026-10-22 and 2026-10-23, 8 added during G4; the mirror measurements behind 1 and 2 are in DESIGN.md Decisions, "Mirroring modules"):

1. Mirror flag: the twin goes where a mirror through the body's centre plane (the plane through the core from front to back) puts it. On a module on that plane (the core, or a chain straight out of its FRONT or BACK face) a flagged connection on its RIGHT face gets a twin on its LEFT face and the other way round. A flag on a face the plane runs through (FRONT, TOP, BOTTOM of such a module) or on a module off the plane does nothing. Not Sims's way (one flag mirrors one subtree) and not "the parent's other side" (front-back pairs on side limbs).
2. Tilts in a mirrored subtree: keep the tilt and rename the faces below it (0 degrees: LEFT and RIGHT swap; 45: TOP and LEFT, BOTTOM and RIGHT swap; 90: TOP and BOTTOM swap), which is exact for every brick. A hinge at 45 degrees is mirrored as -45: one line `DEG_MINUS_45 = -45` in `ModuleRotationsTheta` (the angles the builder looks up), not in `ModuleRotationsIdx` (the choices the decoders pick from), so no existing genotype changes. Accepted consequence: a Sims body with such a hinge cannot be converted to a tree genome, whose checks accept only the three choices.
3. Maximum number of modules reached: grow every chain one module per round (breadth first), so a symmetric genotype stays symmetric.
4. A chain that grows into the body: left to `construct_mjspec_from_graph(graph, repair_overlaps=True)`; the notebook reports how often the body loses modules this way.
5. Two connections on one face of a template: allowed; unfolding builds the first and skips the rest (a hidden gene a later mutation can expose).
6. Crossover: both of Sims's operators in this goal, mixing the parents' template lists and grafting.
7. Copy limit (how many copies of a template appear in a row; a template with a connection to itself and copy limit 4 makes an arm of 4): the gene is a whole number, the same body under any maximum number of modules, and its highest allowed value is 20% of that maximum (6 at 30, 20 at 100).
8. Random genomes (the user, 2026-10-23, after the first generator gave a median body of 3 modules): every template is reached from the core or an earlier template, and a genome whose body has fewer than 10 modules is drawn again (median 18, mean 20, 3.4 draws and 4.5 ms per genome); `mirror=True` or `False` decides whether mirror flags are drawn at all.

Tasks (approved by the user 2026-10-23, one commit each, on branch `sims-genotype`): G1 the `DEG_MINUS_45` line and a test that a -45 hinge on the LEFT face mirrors a +45 hinge on the RIGHT, bent and straight (done 2026-10-23: `tests/unit/test_body_phenotypes/test_robogen_lite/test_mirror.py`, exact to 1e-6 m at 0, 0.5 and -0.8 rad, and a +45 copy is more than 1 cm off when bent); G2 model, validation and JSON save and load (done 2026-10-23: package `ariel.ec.genotypes.sims`, `SimsGenome` of `SimsNode` templates and ordered `SimsConnection`s, node 0 the core, enum genes stored by name in JSON; 28 tests in `tests/unit/test_ec/test_genotypes/test_sims/`, with Hypothesis round-trip and load-boundary tests; the 20% cap on the copy limit depends on the maximum number of modules, so G3 and G4 apply it, not the model); G3 unfolding (decisions 1 to 5 and 7) (done 2026-10-23: `ariel.ec.genotypes.sims.unfold`; 57 tests in `test_unfold.py`, among them every brick and hinge tilt on four faces built and mirrored to within 1 mm, a bent pair of 45-degree hinges, and two Hypothesis properties: any genome unfolds into a tree the builder compiles, and a core that grows only mirrored limbs gives a symmetric body; `ariel.body_phenotypes` now also exports `BrickModule`, `HingeModule` and `ModuleRotationsTheta`, which unfolding reads its frames from); G4 random genotype (done 2026-10-23: `random_genome(rng, max_modules=30, *, mirror=True)` in `generate.py`; 1 to 4 templates, extra connections up to 2 per template, mirror flags half the time when on, terminal flags a tenth of the time, copy limits up to the cap; 7 tests in `test_generate.py`); G5 mutations (change a template or connection, add or remove one, drop templates nothing reaches) (done 2026-10-23: `mutate(genome, rng, max_modules=30, *, mirror=True)` in `mutations.py` applies one operator chosen among those that apply, and every operator changes the genome; dropping unreached templates is an operator of its own, not a clean-up after each mutation, since G2 keeps unreached templates as hidden genes; a template that becomes a hinge moves its connections to the FRONT face; with `mirror=False` no mutation switches a mirror flag on; 71 tests in `test_mutations.py`); G6 crossover and grafting (done 2026-10-23: `crossover(first, second, rng)` and `graft(first, second, rng)` in `crossover.py`; crossover cuts the two template rows at one point, Sims allowed several; connections travel with the template they start from and one past the child's last template points at a random one; grafting points one of `first`'s connections at one of `second`'s templates and drops what nothing reaches, the one place unreached templates go without a mutation asking; 87 tests in `test_crossover.py`); G7 functional notebook and a row in `body_density` (done 2026-10-23: `tests/functional/ec/sims_genome.ipynb`, 6 sections each closed by checks, 5 s; `body_density` gained the rows "Sims, mirror off" and "Sims, mirror on" and a section that checks measure 2 on 1,000 bodies of each, since 100 are too few for a bound of 1.2 (at 100 bodies mirror off reads 1.32 over the six core faces; with 1,000, 1.05). Re-applied after the core regained TOP and BOTTOM (2026-10-23, the user's core-faces change): the measure now covers six faces, and with mirror flags on, each opposite pair (LEFT and RIGHT, FRONT and BACK, TOP and BOTTOM) within 10%. The same day the notebook-folders session found `test_mirrored_limbs_make_symmetric_bodies` failing at 1.10 mm against its 1 mm bound for a chain of 45-degree bricks and hinges; the cause is the modules' quaternion rounding alone (0 mm at every chain length with the rounding off, 0.15 mm at 5 modules and 1.10 mm at 23 with it), so that property now builds without the rounding and checks to 1 micrometre, and the genome is pinned with `@example`).

#### Goal parallelism: done 2026-10-23 (P1-P7; spec, decisions and results in DESIGN.md)

All seven tasks done on branch `parallelism` and fast-forwarded into `main`: `ariel.simulation.process_pool` replaced `MuJoCoWorkerBase` (P1); the gecko trials and `lockstep` live in `tests/functional/simulation/gecko_trials.py`, which the runner puts on the kernel's path (P2); the four slow CPG notebooks run in lockstep rounds through the pool, about 3 h 22 min serially to about 29 min on 16 workers with every printed result the same (P3, P4); evotorch and Ray are out of `uv.lock` and the docs (P5, P6). Added at the user's request: `simulation/parallel_timing.ipynb`, one small search serial against 2 to 16 workers. The shared `.venv` was synced in the main checkout on 2026-10-23 after the four ariel sessions said they need neither evotorch nor Ray. Also done the same day, at the user's say-so: `ty.toml` reads `tests/functional/simulation` as an extra path, and the three ty findings that then showed in this goal's code were fixed (`127ba643`); the 6 ty findings left are in notebooks other goals own (CLAUDE.md, Types (ty)). Nothing is left to build. Left for the user: the runner's `kernel_environment` change for the template `~/Functions/_rsync/python/tools/run_notebooks.py` (not edited here: the function from `tools/run_notebooks.py` and `client.execute(env=kernel_environment(path.resolve().parent))`); deleting branch `parallelism` and removing its worktree; pushing the commits after `1c3f978` (the push of 2026-10-23 holds P1-P7). Not verified: no notebook has used the pool on the Mac yet; the first check there is `uv run --no-sync python tools/run_notebooks.py tests/functional/simulation/parallel_timing.ipynb`.

#### Goal global-standard: spec and tasks (approved 2026-10-18)

Measure (deterministic, no noise; baseline in the Baseline section): from the repo root `uv run --locked ruff format --check`, `uv run --locked ruff check --no-fix`, `uv run --locked mypy .` and `uv run --locked pytest` exit 0 with the settings of the templates in `~/Functions/_rsync/python/` (`ruff.toml` for ruff 0.17, `mypy.ini` with `disallow_any_explicit` and `pydantic.mypy`, `pytest.ini` with `--cov-fail-under=100`) and no new ignores. Behaviour of `src` must not change; a fix that would change behaviour gets a decision from the user first (CLAUDE.md rule). Not covered: pyright, pydoclint (the standard does not name them for the gate).

Done (numbers in DESIGN.md Results): GS1-GS4 (format, lint, types for tests, `setup.py`; `examples/` and `docs/` excluded by the user), GS5 (ruff 0.17.1, template `ruff.toml`, 495 findings to 0), GS6 (template `mypy.ini`, 352 errors to 0), GS9 (records as pydantic models, banned-api clean), GS8 (coverage floor 100, template `pytest.ini`). GS7 was dropped with the exclusion.

Open: none.

#### Goal mujoco-units: done 2026-10-19

Tasks MU1-MU10 are finished (spec, numbers and decisions in DESIGN.md Decisions and Results). Tier 3, left alone on purpose: scope B (actuator and joint templates) and C (material library) are the next goal, D (every per-element attribute) later; Isaac Lab; fixing `hinge.py`, `brick.py`, `core.py`; a datasheet-based servo seed (the reports disagree, see the wiki page `mujoco_parameter_research`); `gamma` and fast gaits were not exercised by the MU10 study.

#### Goal restructure: done 2026-10-19

Tasks R1-R5 and R2d are finished (numbers in DESIGN.md Results). Tier 3, left alone on purpose: `na_cpg.py` (527) and `simple_cpg.py` (418), one concern each and just over the threshold; `genome.py` (624, edited next by cppn-working), `archive.py` (505, one cohesive class) and `_base_world.py` (437, edited next by physics-bugs); the 6 test files over 400 lines that test those files and `test_decoders.py`, `test_pipeline.py`, `test_gl_backend.py`; `examples/` (12 files over 400 lines, out of scope); the six `ariel.utils`-style long imports are gone. Not covered by tests: the `MUJOCO_GL` import order is pinned only for `import ariel` and `import ariel.opengl` (`tests/unit/test_opengl/test_opengl_entry_point.py`).

#### Goal physics-bugs: done 2026-10-19

Decisions (user, 2026-10-19), one per bug:
- `BaseWorld.__init__` loses its `mujoco_config` argument (today it is dropped; `MujocoConfig` holds only `floor_name`). A call that passes it raises `TypeError`. Reason: nobody can use it meaningfully.
- Every world gets the same pleasant green floor. Checkered floors (flat, tilted, flat with target, compound, olympic flat sections) use two greens, light `(0.35, 0.60, 0.35)` and dark `(0.28, 0.52, 0.30)`; plain floors (rugged, crater, amphitheatre, tilted without checker) use the light one; the olympic finish island and cliffs stay. `SimpleTiltedWorld(checker_floor=False)` then works because it gets the constant. Values proposed by Claude, the user chose "green" and a swatch was shown; the real render check is on the Lenovo (see the last task).
- `MorphologicalMeasures` raises `ValueError` naming the edge when an edge has no face or an unknown face (today a bare `KeyError` or a silently smaller grid).
- The xy, xz and yz symmetry measures include the outermost layer (loop bound `(size - 1) // 2 + 1`). Symmetry values of existing robots at least 4 cells wide change, so earlier results that used symmetry are not comparable; the old values of the robots in the tests are recorded in DESIGN.md before the change. The user chose this over keeping the revolve2 behaviour.

Tasks (one commit each, all checks passing before and after; each flips its known-bug test):
- P1 (done 2026-10-19) Remove the `mujoco_config` argument from `BaseWorld` (`_base_world.py`), set `self.mujoco_config = MujocoConfig()` always; check examples and docs for callers first. Risk low. Verify: the known-bug test becomes a `TypeError` test.
- P2 (done 2026-10-19; every edge is checked, so a faceless edge to an already placed module is an error too, which an old test had allowed) `MorphologicalMeasures`: validate the face of every edge in `__init__` (`morphological_grid.py`) and raise `ValueError`. Risk low. Verify: tests with no face and an unknown face; the existing 40 measure tests unchanged.
- P3 (done 2026-10-19; it also fixed a second bug in the same loops: the modules on the mirror plane were counted once per layer, so the divisor was wrong and a symmetric robot did not score 1.0) Symmetry: include the outermost layer (`morphological_grid.py`). Risk medium (changes numbers). First record the old symmetry of the test robots in DESIGN.md; tests: a mirror-symmetric robot 5 and 7 cells wide gives 1.0, values stay in [0, 1].
- P4 (done 2026-10-19) Floor colours: one module of constants in `simulation/environments/` used by all worlds, the tilted-world bug gone, and `tools/render_floors.py` (renders one PNG per world into `__data__/floors/` for the Lenovo check). Risk low (looks only; physics unchanged). Verify: a test per world that the floor texture or geom colour equals the constant; the compiled models still step.
Tier 3 (not done): the CPPN and tree-crossover bugs belong to cppn-working (the `display_genome` crash that an old note named does not exist: checked 2026-10-19, `examples/c_genotypes/cppn_genome_checks.py` prints a genome fine); the `bounding_box_volume` normaliser TODO in `morphological_descriptor.py` needs its own decision.

#### Goal cppn-working: done 2026-10-19

Tasks C1-C3, commits matching `git log --grep '^C[1-3]:'` on branch `cppn-working`; results in DESIGN.md Results.

Tier 3 (not done): max-module and depth limits after a swap (`validate_tree_depth` is not called by `crossover_subtree`; the operators in `mutations.py` do not check size either), a decision for a later goal.

#### Goal functional-notebooks: done 2026-10-19

Tasks N1-N15, commits matching `git log --grep '^N[0-9]'` on branch `functional-notebooks`; results in DESIGN.md Results. Still open: the notebook outputs the Lenovo task must add (`prebuilt_robots`, `opengl_and_video`, `ariel_modules`, `decoders`, `sim_environments`), and the areas with `none yet` in `tests/functional/README.md` (`lynx_mjspec`, `ec/optimizers`, `visualisation`, `visualisation/analysis`; no notebook was approved for them).

Tier 3 (not done): a CI job that runs the notebooks (hooks run them instead; CI has no OpenGL either); notebooks for `examples/` (`examples/` stays outside); executing notebooks inside pytest (slow: `speed_tests` takes about 105 s).

#### Goal speed-up: in progress (S1 and S2 done and merged; S3 waits for approval)

Phase 0 decisions (user, 2026-10-20): all four workloads matter (evolution run, simulation only, body building, test suite); all three metrics are tracked, wall-clock time is the one that counts. Workload definitions and why they are built this way are in DESIGN.md Specs. Phase 0 left: the baseline (see Current state), the entry in CLAUDE.md commands, and noting which hot paths have no pinning test. Known so far: the evolution workload has no golden-output test (a changed fitness for the same seed would be the check; the benchmark is seeded, so compare the final best fitness before and after a change, and add a pin before touching a hot path); `construct_mjspec_from_graph` is pinned by `test_constructor_xml.py` (sha256 of 4 bodies). Tasks: not written (they need Phases 1 to 3 and the user's approval).

Phase 1 profile (2026-10-20; `cProfile` from the standard library plus phase timers, both throwaway scripts; the workloads' wall time excludes imports, which take 2.24 s once, 0.88 s of it `torch` through `ariel.simulation.controllers.na_cpg`). `cProfile` does not see MuJoCo's C work behind `MjSpec.attach_body` and `compile`, so it showed 11.3 s for an evolution run that takes 16.5 s; the phase timers close the gap. Evolution (220 evaluations of 15-module bodies, 1000 steps each): `mujoco.mj_step` loop 8.98 s (52%); `World.spawn` 3.44 s (20%, 15.6 ms each); `spec.compile()` of the world with the robot 3.20 s (19%, 14.5 ms each); building the body 0.89 s (5%); creating the world 0.31 s (2%); the rest (selection, crossover, the database) about 1%. Simulation: `mj_step` is 99.8%, so nothing in this repo is left to gain. Bodies (60 plain and 60 repaired): `quaternion.from_euler_angles` with its `numpy.roll` 0.51 of 1.96 s (26%), `trimesh` convex hulls for the overlap test 0.35 s (18%). Tests: 1229 tests, the sum of test times is 47.5 s, the rest of the 74 s is collection and coverage; the ten slowest are 57% of the test time (`test_workers.py` 6.2 s and 2.2 s, five `test_run_notebooks.py` tests 4.7, 2.3, 1.9, 1.7 and 1.6 s, `test_gl_manager.py` 3.3 s, `test_gl_backend.py` 1.7 and 1.3 s); they start real processes and kernels on purpose. Why spawn and compile cost 15 ms each: the world holds two procedural textures (a 512 by 3072 skybox and a 600 by 600 floor, 5.8 MB of texture data) that MuJoCo regenerates on every compile, an empty world alone compiles in 14.5 ms, and `_find_lowest_position` (`src/ariel/simulation/environments/_base_world.py:143`) compiles the whole world only to read where the robot's geoms are. Experiment (throwaway, commit not made): compiling a copy of the spec with its textures and materials removed takes 0.8 ms instead of 14.6 ms and gives bit-identical `geom_xpos`, `geom_xmat` and `geom_size` for a random 15-module body.

Phase 3 task list (needs the user's approval; no code outside `tools/` and its tests changes before that). Hot paths with no pinning test: the evolution workload has no golden output, so S1 adds its own test (below).
- Tier 1, S1 (done 2026-10-20, approved by the user; evolution 16.564 s to 13.922 s; DESIGN.md Results; the implementation compiles with 1 by 1 textures in place instead of a texture-free copy, see DESIGN.md Decisions): in `_find_lowest_position` and `_find_contacts` (`_base_world.py`), compile a copy of the spec without textures and materials instead of the full spec. Touches one file. Share: spawn is 20% of evolution. Estimate: about 3.0 s of 16.6 s (18%), measured on the experiment above (0.8 ms against 14.6 ms, 220 times). Risk low: texture data cannot change geom positions or contacts. Complexity: about 10 lines, no new concept. Verification: a new test that spawns random bodies and asserts the lowest point and the contacts equal those from the full compile (the old path kept in the test only), the existing spawn tests unchanged, then `tools/benchmark.py evolution --runs 10` against 16.564 s (spread 1.2 s).
- Tier 2, S2 (done 2026-10-20, approved by the user; bodies 2.211 s to 1.282 s, DESIGN.md Results): a direct formula for `quaternion.from_euler_angles` in `src/ariel/body_phenotypes/quaternions.py:18` (the library call plus `numpy.roll` costs 18 us each). Share: 26% of bodies, 1.6% of evolution. Estimate: bodies about 0.4 s of 2.2 s (18%), evolution inside the noise. Risk medium: the result must be bit-identical, otherwise the constructor XML pinned by the tests changes; Complexity: about 15 lines. Verification: compare against the library on 10000 random angle triples in a test, the XML pin tests, `bodies` benchmark.

#### Goal no-overlap: done 2026-10-19

Tasks O1-O6, commits matching `git log --grep '^O[1-6]:'` on branch `no-overlap`; spec in DESIGN.md Specs, numbers in DESIGN.md Results, the dependency list (python-fcl, Cython, trimesh) in `pyproject.toml`.

Tier 3 (not done, with the reason): repair when joints move (needs simulation, outside the goal); the repair on by default or inside the decoders (the user chose opt-in); incremental collision checks to save the rebuild per round (only if the repair time becomes a problem; 10.3 to 31.4 ms per body now); mesh geoms (none exist); regrowing pruned modules.

#### Goal types-zero: done 2026-10-21

Tasks Z1-Z9, commits matching `git log --grep '^Z[1-9]:'` on branch `types-zero`; spec in DESIGN.md Specs, numbers per task in DESIGN.md Results, the 30 reasoned ignores left in DESIGN.md Gotchas.

Tier 3 (not planned, with the reason): editing the generated stubs (spec: casts instead); making ty or pyright block a hook or CI (not asked; ty is before 1.0); fixing `docs/` and `examples/` (out of scope, stale-imports entry in Known problems); `pydoclint` (separate decision, T17).

#### Goal geometry-measures: done 2026-10-21

Tasks M1-M6, commits matching `git log --grep '^M[1-6]:'` on branch `geometry-measures`; spec in DESIGN.md Specs, numbers in DESIGN.md Results.

Tier 3 (not done, with the reason): measures of a moving robot (non-goal); a speed budget or caching the compile (no budget set; 2.44 ms per body, only if it becomes a problem); renaming the prebuilt robots' parts to the constructor scheme (other code may use the names); new measures (non-goal). Left as it was: `examples/c_genotypes/5_body_evolution_cppn.py` now builds the robot before measuring, but it still fails earlier on the missing module `decoders.score_cube` (Known problems, stale imports).

#### Last task: gl-autodetect check on the Lenovo (Linux): done 2026-10-21 on this Linux machine instead (user's choice)

The probe selects osmesa here (egl works too); `tools/run_notebooks.py` runs the three OpenGL notebooks without `MUJOCO_GL` (its probe now imports `ariel.rendering`), the notebooks import `ariel.rendering` before `mujoco`, `prebuilt_robots.ipynb` has its rendered pictures saved, and `examples/a_mujoco/3_cameras_in_simulation.py` renders offscreen (DESIGN.md Results, render task). A run on macOS or Windows is still missing (Known problems, gl-autodetect).

#### Goal physics-wiki: tasks (approved; all done)

W1-W4 are done (see DESIGN.md Results); the wiki structure test now pins the layout.

Tier 1 (restructure, low risk): done.

Tier 2 (new content): W5, W6, W7, W8 and W9 are done (fetch lists approved 2026-10-18; W8 downloads approved 2026-10-19).
- W8 done 2026-10-19: refreshed in place, nothing deleted (DESIGN.md Results).

Risk across Tier 2: medium (fetched content is summarised by a model; I check the equations and defaults against the page). Complexity: pages added only, no new dependency. New tasks need approval.

#### Tier 3: left alone on purpose (not executed)

- Raise unit coverage from 54% to the 100% target (`fail_under` is 54 now): large, and not part of an approved goal; areas with no tests are listed under Known problems.
- Characterisation tests for the dashboards: they left `main`; revisit on `feature-dashboard`.
- Lint and type fixes in `examples/` (ruff 1274 findings) and `docs/`: outside `src` and `tests`.
- `pydoclint` (166 findings, hook left out): not worked on. (Pyright to zero and the known-bug lines were done by the goal types-zero.)
- Resolve the `morphological_descriptor.py` normaliser TODO (`# TODO: verify that bounding_box_volume ...`): needs a behaviour decision.
- gl-autodetect extras that the spec lists as non-goals: a detector for driver changes (only a mujoco version or platform change triggers a re-probe; `python -m ariel.opengl.gl_manager` covers the rest), a real render benchmark, fixing the 6 examples that import `mujoco` before `ariel` (`3_cameras_in_simulation.py` was fixed by the render task), and a setting to turn the probe off.

### Open questions, settled

- Branches on `origin` (`ci-group/ariel`), reviewed 2026-10-17 against `origin/main` (compare file contents; "identical" means the branch's changed files match `origin/main` exactly). They belong to other people and the user has no write rights, so nothing was deleted there; this list is for the maintainers. The user's fork (`Jacopo-DM/ariel`) got the same 15 branches when it was created; on 2026-10-17 the user had 14 of them deleted there (all but `main` and `gh-pages`). The originals stay on `ci-group/ariel`.
  - Reviewed in detail on 2026-10-17: only the physics fix (see below) and `hardware` had content worth keeping. Merged, candidates to delete: `ai-use` (17 of 17 files identical), `prebuilt_bodies` (2 of 2), `JohnGrigoriadis-patch-1` (1 of 1), `john-dev` (15 of 16), `dev` (189 of 221), `lynx_arm` (74 of 97; the rest is mostly wiki and examples).
  - Unmerged work: `spear` and `drones` (drone builder and research code, 47k and 74k lines; they share `examples/spear/`, likely one line of work), `hardware` (new morphologies, `src/ariel/hardware/`, based on an old tree), `guszti-kevin-aron` (RL and plotting experiments), `physics-dev` and `physics-dev-self-contact-fix` (overlapping, neither merged), `john-readme` (README rewrite), `aron_dev` (April, 12 of 18 files identical).
  - Leave alone: `gh-pages` (Sphinx deploy output), tag `er-book`.
- Notebook deletions beyond `tests/functional/cpg.ipynb` (proposed 2026-10-22; the user chose on 2026-10-22 to delete `docs/source/genotype_docs/vector_docs.ipynb` (goal docs-notebooks) and keep `tests/functional/external_libs.ipynb` (goal notebook-folders gives it checks)). The user chose on 2026-10-23 to fold `utils.ipynb` into `sim_environments`; done in notebook-folders NF3.

### Known problems, settled, and behaviour changes

- Notebook audit (2026-10-22, side session; every tracked notebook read, ARIEL imports resolved, then every notebook run once on `main` at `c5dd2f7` in the save run, branch `notebooks-rerun`). No notebook has an unresolvable `from ariel... import`. Run results: all 17 functional notebooks run pass. Of the 15 docs notebooks run, 7 passed (`tree_docs`, `lynx_arm`, `ea_example_ackley`, `ea_example_queens`, `nde_docs`, `cppn_docs`, `modular_robots`; the last three only with `MUJOCO_GL=egl`, see below) and 8 failed; `quickstart_modular_robots` and `tutorial_nde_cpg` (`hard_bounds`) were fixed the same day (below), leaving 6: `parallel_ackley`, `robot_evolution`, `mujoco_worker` (below), and `db_with_pandas`, `db_with_polars`, `db_with_sqlite3` (`OperationalError: unable to open database file`: they read `__data__/database.db`, which only exists after an evolution run wrote it, and they say nothing about producing it). Docs notebooks have to run in a copy of their own folder (DESIGN.md Gotchas). Problems:
  - Fixed 2026-10-22 (branch `cpg-videos`): `docs/source/quickstart_modular_robots.ipynb` and `docs/source/tutorial_nde_cpg.ipynb` called `NaCPG(adjacency_dict=..., hard_bounds=(-np.pi / 2, np.pi / 2))`; `NaCPG` has no `hard_bounds` (that was `SimpleCPG`'s; `NaCPG` takes `angle_limits`), so both raised `TypeError`. Renamed to `angle_limits`; both then ran clean (about 5 s each, executed in a scratch copy of `docs/source` with `jupyter execute --inplace`) and were saved with their outputs. Nothing runs the docs notebooks, so nothing had caught it (DESIGN.md Gotchas).
  - Gone 2026-10-23 (goal parallelism P6, deleted with Ray): `docs/source/parallel_robot_eval/parallel_ackley.ipynb`: same `parents[idx]` crossover bug; Ray (see goal parallelism; Ray is installed, through `evotorch`). Run result: `run(evaluate_pop_parallel, label="parallel")` raises `TypeError: evaluate_pop_parallel() missing 1 required positional argument: 'population'`.
  - Fixed 2026-10-23 (goal parallelism P6: rewritten as `process_pool.ipynb` around `process_pool`, run once, serial 66.6 s and 8 workers 20.3 s): `docs/source/parallel_robot_eval/mujoco_worker.ipynb` (run result): `LocomotionConfig(spawn_position=..., target_position=..., seed=...)` raises `TypeError: LocomotionConfig.__init__() got an unexpected keyword argument 'spawn_position'`; the `locomotion_worker.py` beside it defines other fields.
  - `parallel_ackley.ipynb` carries saved outputs from a Windows run (March 2026) with personal paths (`C:\Users\johng`, `d:\University\EC TA\ariel`).
  - `docs/source/parallel_robot_eval/mujoco_worker.ipynb`: "Step 1, Import `MuJoCoWorkerBase` and `EvalConfig`" but the cell imports only `get_context`; `locomotion_worker.py` next to it is an older copy of `examples/parallel_robot_eval.py`.
  - `tests/functional/speed_tests.ipynb`: the instantiation loops start the timer once before the loop over world classes, so each printed time is a running total, not that class's time; in the spawn cells `msg = "With Floor..."` is overwritten by the next line, so the label never prints; `load_precompiled=True` and `False` print the same times and the notebook does not say why.
  - `tests/functional/nde.ipynb`: the section "Standard Normal" samples `RNG.random` (uniform on [0, 1)); `SPAWN_POS` and `TARGET_POSITION` are unused; it states no conclusion.
  - `tests/functional/ariel_modules.ipynb` is titled "Modules" but renders an empty `SimpleFlatWorld`; `tests/functional/decoders.ipynb` covers only `HighProbabilityDecoder` and its comment "Set random colors for geoms" sets the alpha to 0.5.
  - `tests/functional/sim_environments.ipynb`: cell 7 spawns a test object into every world, a box 0.4 m on a side and a sphere of radius 0.1 m at MuJoCo's default density 1000 kg/m^3 (64 + 4.19 = 68.19 kg), so the physical-checks gate warns `UserWarning: body 'robot1_world': body_mass = 68.1888 kg is outside 0.001 to 20` for each world (still on `main` at `c5dd2f7`; the warning is right, the notebook should spawn a smaller or lighter object).
  - No checks: none of the 16 docs notebooks has an assert (they belong to goal docs-notebooks). The functional notebooks are fixed: since goal notebook-folders (2026-10-23) every section of every one ends with checks, and `tests/unit/test_notebook_sections.py` holds them to it.
- Stale imports in `examples/`, `docs/` and `tests/functional/` (found 2026-10-19 by resolving every `from ariel... import`, 16 of them, none caused by the restructure): `decoders.hi_prob_decoding` no longer has `load_graph_from_json`, `save_graph_as_json` or `draw_graph` (they live in `decoders/_blueprint.py` and are exported by `decoders`; the six examples that used the old path import from `decoders` since 2026-10-21); `docs/source/robot_systems/lynx_arm.ipynb` (imported `ariel.body_phenotypes.Lynx_Arm...`) and `docs/source/genotype_docs/tree_docs.ipynb` (imported `operators_1` and `validation_1`) were fixed on 2026-10-21 and run top to bottom; on that day every `ariel` import in `examples/`, `docs/` and `tools/` resolves (checked by importing each one). The examples and docs are outside lint and type checks, so nothing caught them. ty in the editor (2026-10-21, before `ty.toml` excluded `docs/`) also showed calls in `docs/source/EA_intro/` (`fitness_plot.py`, the notebooks; the `robot_evolution*.py` scripts were deleted on 2026-10-21, DESIGN.md Decisions, docs prune) that no longer match the current API: arguments to `NeuralDevelopmentalEncoding`, the controller, `TreeGenome` methods and `crossover_subtree`, an invalid `forward` override, `to_dict` on the wrong type.
Other problems:
- Behaviour changed by cpg-variants (2026-10-21, approved by the user): `SimpleCPG` is gone; its examples use `HopfCPG`, whose genome is 4 groups of `n` values instead of 5 (`ha` dropped, `b` became `offset`), so genomes and databases saved by those examples before cannot be replayed. Every CPG now follows the simulation clock, so `NaCPG` under `Controller` runs 12.5 times faster than before (at the frequency it was asked for); gaits and fitness numbers from earlier NA-CPG runs do not reproduce. `NaCPG.constraint_function` takes the step length, and `NaCPG.main` and its demo are gone (the notebooks replace them). `forward(0.0)` resets without stepping. The distances in `cpg_locomotion` were measured with today's module sizes and the 2.5 ms timestep; the physical-checks branch changes both (bricks 7.5 cm, core 15 cm, timestep 3.75 ms), so rerun that notebook (`uv run --no-sync python tools/run_notebooks.py tests/functional/cpg_locomotion.ipynb --save`, about 22 minutes) once both branches are on `main`.
- Behaviour changed by physics-bugs P4 (2026-10-19, approved): every world's floor is green now (checker: `(0.28, 0.52, 0.30)` and `(0.35, 0.60, 0.35)`, plain: the light one; before: dark blue checker and brown plain floors); videos and pictures from before look different. The olympic finish island and cliffs are unchanged. Seen in a real render on 2026-10-21 (`tools/render_floors.py`, this machine). `SimpleTiltedWorld(checker_floor=False)` works.
- Behaviour changed by physics-bugs P3 (2026-10-19, approved): the xy, xz and yz symmetry of `MorphologicalMeasures` changed for every robot (old and new values for seven test robots in DESIGN.md Results); fitness numbers from earlier runs that used `symmetry` are not comparable. P2: an edge without a valid face now raises `ValueError` (before: `KeyError` or a silently smaller grid).
- Behaviour changed by geometry-measures (2026-10-21, approved): `MorphologicalMeasures` takes a built robot, and the bounding box (now metres), `coverage`, `size`, `proportion`, `proportion_2d`, `is_2d` and the three symmetries describe its real geometry; values from earlier runs (grid boxes) are not comparable. The count measures are unchanged (golden values in `tests/unit/test_body_phenotypes/golden_counts.json`).
- Behaviour changed by the property tests (2026-10-21, approved one by one): `gl_manager._parse_worker_output` returns `BackendResult(ok=False, error="worker output unreadable")` when the probe's last line reports success without a numeric `render_ms` (before: `KeyError`, `ValueError` or `TypeError`).
- Behaviour changed by the property tests (2026-10-21, approved): `cppn_neat.IdManager.load` reads the state file through a pydantic model with strict integer counters, so a file that is not valid UTF-8 JSON, not an object, or holds a non-integer counter (`null`, `"x"`, `[1]`, `1.5`, `true`) prints the error and starts both counters at 0, as broken JSON already did (before: `UnicodeDecodeError`, `AttributeError` or `TypeError`, or a float id such as `2.5`).
- Behaviour changed by the property tests (2026-10-21, approved): `robogen_lite.decoders.load_graph_from_json` raises `ValueError` for any file that is not a node-link graph (before: `KeyError` for a missing `nodes`, `edges`, `id`, `source` or `target`, `AttributeError` for JSON that is not an object, `TypeError` for `nodes` or `edges` that are not lists), and for a file whose own `"directed": false` or `"multigraph": true` made networkx return an undirected `Graph` or a multigraph instead of the promised `DiGraph` (before: loaded silently). Files written by `save_graph_as_json` always say `"directed": true` and load as before.
- Behaviour changed by the seachange ports (2026-10-21, approved by the user, same behaviour as `~/projects/seachange` commit `9d4c290`): `EA(..., restart=X)` raises `ValueError` ("restart source and db_file_path are the same file") when the database it would write to (`db_file_path`, or `config.db_file_path` when `None`) resolves to `X`, in every `db_handling` mode, before opening either file. Before: without `db_file_path` and with the default name, `"delete"` removed the run being restarted after reading it (102 KB to 32 KB in seachange's check) and `"halt"` raised a generic `FileExistsError`. Rejected there (user's choice): writing to a derived name such as `database_restart.db`, and a check inside `setup_database`, which knows nothing about restarts.
- Behaviour changed by the seachange ports (2026-10-21, approved by the user, same behaviour as `~/projects/seachange` commit `3f20e83`): `FloatsGenerator.uniform`, `normal` and `lognormal` with `size=None` return one plain `float` (before: `AttributeError: 'float' object has no attribute 'tolist'`), as numpy does; `IntegersGenerator.integers` and both `choice` methods already returned one number there. `@overload`s on the six methods tell the type checkers that `size=None` gives a `float` or `int` and an `int` size gives a list; a `Sequence[int]` size keeps its annotation. Rejected there (user's choice): a one-item list, and a plain union return type.
- Behaviour changed by the dead-weight removal (2026-10-21, approved by the user): importing `ariel.parameters` (`ariel_modules`, `mujoco_params`), `ariel.ec.genotypes.nde` or `ariel.ec.optimizers.revde` no longer creates `__data__/` in the current folder (before: each ran `DATA.mkdir` at import and nothing wrote there); their unused module names `SCRIPT_NAME`, `CWD`, `DATA` (and `SEED`, `RNG` in the two `parameters` modules, `WeightType` and `DimensionType` in `mujoco_params`) are gone. `tests/unit/test_import_writes_nothing.py` pins it. Removed public names that nothing read: `ariel.simulation.tasks.tasks` and `_task_fitness_function_map_` (the package now lists its five fitness functions in `__all__`), `olympic_arena.USE_DEGREES`, and the `PerlinNoise` field `norm_methods` (`PerlinNoise(norm_methods=...)` now raises `TypeError`). Removed demo code that only its own tests ran: the package `ariel.ec.genotypes.cppn` (its one module `cppn_decoding.py` decoded a random CPPN robot and opened the viewer; the CPPN genome and decoder live in `robogen_lite.cppn_neat` and `decoders`), and the `__main__` blocks of `nde.py`, `lynx_arm.py` and `olympic_arena.py` (`python -m` on them now does nothing; `tools/compile_terrains.py` stores the arena XML).
- Behaviour changed by physical-checks PC5 (approved as B3 of the spec): `ArmConfig(tube_lengths=..., rotation_angles=...)` takes quantities (`10 * u.cm`, `-90 * u.deg`); a plain number is refused. The arm itself is unchanged (`test_arm_units.py` pins its masses and sizes, checked against the code before the change).
- Behaviour changed by physical-checks PC4 (approved as B2 of the spec): `Seeds().length_scale` is the measured brick's edge, 0.075 m (was the constant `DEFAULT_LENGTH_SCALE`, 0.05 m, now removed); every world's timestep is 3.75 ms (was 2.5 ms) and the contact time constant 21 ms (was 14 ms); all 9 bands pass and 21 of 156 settings differ from MuJoCo's defaults, as before; `docs/source/mujoco_parameters.md` regenerated.
- Behaviour changed by physical-checks PC3 (approved as B1 of the spec): every robot has the measured modules. Brick 10 cm and 55 g to 7.5 cm and 59.5 g; core 20 cm and 1 kg to 15 cm and 1386.1 g (battery and camera); hinge 10 cm long, joint at 6 cm, 120 g (60 g counted twice on the `hinge` body) to 7.5 cm long, joint 31.74 mm from the parent face, a 16.2 g fork on the parent and an 81.0 g cradle with the servo on the child, plus 0.85 g of cable for each further step from the core. Gaits, fitness values, pictures and videos change; the XML hashes in `test_john_set.py` and `test_constructor_xml.py`, the core side in `test_morphological_geometry.py` and the `morphology` notebook, and the module sizes in `test_measure_overlap.py` were updated for it; `tools/measure_overlap.py` counts 32, 54, 35 overlapping bodies of 60 (30, 51, 32 before), all repaired. `tools/robot_builder.html` has the new sizes but was not opened in a browser here. The docs notebooks under `docs/` keep their old saved pictures (examples-revision). `cpg.ipynb` was not re-saved, because another session edits it.
- Behaviour changed by physical-checks PC1 (approved as B3 of the spec): `ArielModulesConfig` holds the records `brick`, `core`, `hinge` (measured values) and `servo` instead of `BRICK_MASS`, `BRICK_DIMENSIONS` and `ACTUATOR`; the environment variable `BRICK_MASS=0.1` is now `BRICK__MASS="0.1 kg"`, and a value without a unit is refused. Until PC3 the modules keep their old numbers (`brick.py` has its own constants, like `core.py` and `hinge.py`).
- Behaviour changed by the servo record (2026-10-21, the user asked for it): `ariel.parameters.ariel_modules.SER0019` (bare floats: `MIN_ANGLE`/`MAX_ANGLE` of -pi and pi, which is 360 degrees for a 180-degree servo, `STALL_TORQUE = 13.5` in kg cm, sizes in mm next to a brick in m) is replaced by `ariel.parameters.DSSM15`, every value an astropy quantity from the DFRobot datasheet stored in SI (stall torque 1.324 N m at 6 V, angle range pi rad); `ArielModulesConfig().ACTUATOR` is a `DSSM15`. Nothing in the simulation read the old values (the hinge's actuator sets its own `ctrlrange`); the `parameters` notebook and `test_config.py` did.
- Behaviour changed by MU8 (intended, approved with the mujoco-units spec): every world now runs at the derived timestep (2.5 ms; before, MuJoCo's 2 ms because `MujocoConfig.timestep` was never applied), gravity 9.80665 (was 9.81), air density 1.204 and viscosity 1.81e-5 (were 0, so fluid forces on every body were off and are now on), contact `solref` time constant 14 ms (was 20 ms). `BaseWorld(mujoco_config=...)` was removed by physics-bugs P1 (2026-10-19): the argument was dropped silently, a call that passes it now raises `TypeError`. Worlds saved with `store_to_xml` / `compile_terrains.py` into `simulation/environments/pre_compiled/` freeze the settings of the day they were made and `load_precompiled=True` reloads them; none exist now, and a stored file must be regenerated after a seed change.
- Bugs found while writing the GS8 tests (pinned by tests that name the bug, not fixed, they change behaviour): the world and measure bugs found there were fixed by physics-bugs P1-P4, the CPPN and tree bugs by cppn-working C1-C3; the grid code with the unreachable guards (`bounding_box_volume`, `size`, `_graph_to_grid`) is gone since geometry-measures.
- Not-owned files: none; the tree was clean.
