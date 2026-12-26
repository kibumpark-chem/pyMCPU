# Checkpointing and resume

Long runs, replica exchange in particular, often outlast one job allocation.
Every runner can save its state to a checkpoint and continue from it later.
Checkpointing is on by default.

## Settings

A YAML config takes the settings in a `checkpointing` block, or at its top
level; a JSON config takes them in a `checkpoint` block:

```yaml
checkpointing:
  enabled: true                 # false: write no checkpoint at all
  checkpoint_dir: checkpoints   # where the files go
  checkpoint_interval: 50       # save every 50 cycles
  keep_last_n: 3                # numbered checkpoints to keep
  resume: false                 # true to continue from the last checkpoint
```

A cycle is one round of MC steps and swaps in replica exchange. In a folding
run it is a block of MC steps: 1000 by default in a YAML config, and one
`report_interval` in a JSON config; [`mcpu run`](cli.rst) says how to change
it. To turn checkpointing off, set `enabled: false` or `checkpoint_dir: null`:
the run then writes no checkpoint, and no checkpoint directory. The `mcpu run`
options `--checkpoint-dir`, `--checkpoint-interval`, `--keep-last-n` and
`--resume` override these settings, except that a run with `enabled: false`
writes no checkpoint whatever they say; see [Command-line interface](cli.rst).

## When a run saves

- Every `checkpoint_interval` cycles.
- At the end of the run, except under MPI, where only the interval applies.
  A folding run that stops early (`q_threshold`) saves where it stops.
- Replica exchange also saves when it receives SIGTERM or SIGINT, as from
  `scancel`, a job time limit or Ctrl-C: it finishes the current cycle, saves
  and stops. A folding run does not, and resumes from its last regular save.

## Files

| File | Contents |
|---|---|
| `checkpoint_cycle_000050.chk` | Saved at cycle 50 |
| `last.chk` | The most recent save |

Only the newest `keep_last_n` numbered files are kept; `last.chk` always is.
Each file is written under a temporary name and then renamed, so a crash
during a save leaves the previous checkpoint intact.

A checkpoint holds what the run needs to continue exactly: the coordinates of
every replica, its position in the run, the random number streams of the MC
moves and of the exchanges, the move counters, the exchange counts, and how
much of each output file had been written.

## Resuming

```bash
mcpu run config.yaml --resume
```

or set `resume: true` in the config. The run continues after the state in
`last.chk` in `checkpoint_dir`. Output files are first cut back to what had
been written at that checkpoint and then appended to, so nothing written after
the last save is duplicated. This covers the XTC, CSV, HDF5 and NPZ files
pyMCPU writes.

A resume from one of the regular saves, made every `checkpoint_interval`
cycles, continues the run exactly. With the same build and interval, the XTC,
CSV and `rex_stats.json` files then come out byte for byte as if the run had
never stopped, however many times it is resumed this way. This is the case
after a job is killed outright, as by SIGKILL, and after an MPI job ends
between saves. A node failure is different: the checkpoint is synced to disk,
but the trajectory and log files are only flushed to the operating system, so
a crash of the node can lose output written before the last save. A resume
then keeps what is on disk (warning when a trajectory is shorter than the
checkpoint says) and continues from the checkpoint, which leaves a gap in the
files. A save at any other cycle is one the uninterrupted
run does not make, and it changes what follows, because each save reads the MC
random state, which discards a cached normal draw. Replica exchange saves
where it stops on SIGTERM or SIGINT, and a single-process replica-exchange or
folding job saves at its last cycle. When that is not one of the regular
saves, a run resumed from it continues along a different trajectory, just as
valid, and its files still hold each frame and row once. A different
`checkpoint_interval` changes the trajectory for the same reason.

If there is no checkpoint yet, folding and MPI replica exchange start from the
beginning, while single-process replica exchange stops with an error.

Under MPI, rank 0 writes and reads the checkpoint, which covers every replica.

### Checkpoints from other versions and other settings

Every checkpoint records its format version, and a file newer than the
installed pyMCPU understands is refused. It also records what the run was
built with, and a run resumed with something different stops with an error
that says what differs, gives both values, and names the setting that
resumes it:

- The force field (`forcefield:`). Checkpoints from before this was recorded
  count as mcpu07.
- The parameter set (`param_set:`, default `mcpu07`) and a signature of its
  files: a sha256 over the tables and constants the force field reads,
  including the set's own `constants/paramset.json` when it has one
  (`MCPUForceField.param_signature`). The same files in another folder
  resume the run; other files do not, and the error names the folder the
  checkpoint was written with (its real path, links resolved), to pass as
  `param_dir:`, or says that the files in this run's folder have changed
  since, when that is the same folder. Checkpoints from
  before this was recorded count as mcpu07. They resume under it with a
  one-line warning, because their files cannot be checked.
- The hydrogen-bond sheet factor the run used: `forcefield_options:
  {hbond_beta_favor: ...}` when the config gives one, otherwise the parameter
  set's own (from its `constants/paramset.json`), otherwise 2.0, as for
  mcpu07. Checkpoints from before it was recorded count as legacy MCPU's 3.0,
  so resume one of those with `hbond_beta_favor: 3.0`.
- The rotamer library (`rotamer_library`, default `dunbrack2002_sym`).
  Checkpoints from before it was recorded count as `dunbrack2002`, so resume
  one of those with `rotamer_library: dunbrack2002`.
- The hard core the run used (see "The hard core" in the force-field docs):
  `forcefield_options` `clash_alpha` and `clash_bond_exclusion` when the
  config gives them, otherwise the parameter set's own (from its
  `constants/paramset.json`; mcpu26 gives 0.85 and 3), otherwise mcpu07's;
  and `clash_start_exemption`. Checkpoints from before they were recorded
  count as mcpu07's: 0.75, 0 and true.

A checkpoint whose atom count does not match the system stops with an error
that names both counts. Format version 2 stores each glycine CA once, so a
version 1 checkpoint of a protein with glycine cannot be resumed; start that
run again from its input structure. Version 1 checkpoints of glycine-free
proteins still resume. A checkpoint of parameter files other than the mcpu07
files pyMCPU 0.1.0 shipped (another set, or mcpu07 with other tables) is
written as format version 3. pyMCPU 0.1.0, which cannot check parameter
files, refuses it as newer than it understands instead of resuming it under
its own legacy set; other checkpoints stay at version 2. A checkpoint of clash
options other than mcpu07's is written as format version 4, which a pyMCPU
that cannot check them refuses.

### Exact continuation

The MC random state is saved as text written by the C++ standard library, so
the same random stream continues only with the same pyMCPU build, or one built
against a compatible libstdc++. With another build, the coordinates, cycle
count and exchange state still restore, but the run continues with a
different random stream.
