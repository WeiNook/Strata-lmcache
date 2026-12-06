# What a rented 2x3090 box showed, 2026-12-06

Image `ghcr.io/weinook/strata-lmcache:0.2.18-lmcache.vast`, two engines (`--model IQ2_XS`, 32768 context, one card
each) and one LMCache store on the same container.  The engine was sent the same ~27 K token prompt twice, once on
8087 (engine `a`) and once on 8088 (engine `b`).

## The machinery works

```
strata serve: shared cache: handed 26976 tokens (590 MiB) to the store and kept in the RAM tier in 370.0 ms
strata serve: shared cache: published 26976 tokens (evicted from RAM) id=98cf3a362dd07694/0b30a33db3c8d3c9 in 2924.3 ms
lmcache_state connected=1 published=1 published_mib=502 restored=0 restored_mib=0 hit=0 miss=0 rejected=2 failed=0
```

The store really holds the conversation: `total_object_count=105` objects, 502 MiB, `active_sessions` in the hundreds.
A second engine reaches it and probes 72 head keys.

## The prefix is not the problem

```
strata serve: shared cache: window probe: the first 8192 tokens are identical (the divergence is past them, or the store lost the objects)
```

`b` found every window of the first 8192 tokens - so its prompt matches `a`'s byte for byte there.  The earlier theory
of a divergent preamble (system prompt, cwd, date) is wrong for this pair.

## The head is never written, and that is the miss

```
strata serve: shared cache: head skipped at turn=26880 (newest checkpoint 0, head already at 0; every=16384)
strata serve: shared cache: no session for 26945 tokens: 72 probes from 26880 down to 8704
strata serve: shared cache: no hit for 26945 tokens id=98cf3a36…
```

`publish` wants to place the head at the newest checkpoint (`newest checkpoint N`, `lmcache_tier.cpp` step 2), and it
sees **none** (`newest checkpoint 0`) even though the request itself reports `1 checkpoints` and the checkpoint pool
says `took 1 checkpoint ready from the pool`.  So `image.checkpoints` is empty for the parked conversation and no head
ever reaches the store; only the windows do.  `restore` has no window-walk path - it looks for a head and nothing
else - hence `no session for this prefix` on every other engine, with the windows sitting right there.

Two consequences worth following up in the engine:

1. a parked conversation should carry the checkpoints its request used, or `publish` should fall back to
   `turn_end` when the list is empty (the `turn_end < head_every` branch already does exactly that);
2. `restore` could resume from the windows it can see (`window 0` matched here) instead of giving up when no head is
   found - at 27 K tokens that is a 27 K recompute versus a 27 K read.

## A setting that makes it worse

`STRATA_LMCACHE_HEAD_CHECKPOINTS=0` (what the first version of the vast template used) keeps no checkpoints in the
head at all; the default is 1 and the template now defaults to it.

## The same box, `STRATA_LMCACHE_HEAD_EVERY=0`: cross-instance reuse works

`head_every=0` takes the branch the fix now makes automatic (head at the turn's end, no checkpoint needed).  Same ~27 K
token prompt on both engines, `a` first:

```
a: shared cache: head end=26880 key=0eb4aab0/2795b650 (turn=26880 every=0 parts=24)
b: shared cache: head found at 26880 for 26945 tokens (key=0eb4aab0/2795b650, probes=1)
b: shared cache: read 26880 tokens back in 4945.4 ms (this prompt starts with 26880 of them)
b: conversation cache: restored 26880 tokens (live) in 89.6 ms
b: lmcache_state connected=1 published=0 restored=1 restored_mib=476 hit=1 miss=0 rejected=0 failed=0
```

The request that took 15.2 s cold (engine `a`) took 6.4 s on engine `b`, with 26880 of 26945 tokens read from the
store instead of recomputed.  That is the first run in this exercise where one engine reused another's work, and it
confirms the diagnosis: the missing piece was the head, never the prefix.

## The fix, compiled in the box, with the default `HEAD_EVERY=16384`

The toolkit (CUDA 13 + ninja) was installed inside the running container, the engine rebuilt from `main`
(`86-real` only, 137 targets, ~3 minutes on 48 cores) and the component swapped in - no new image, no second model
download.  Same test, a fresh prompt:

```
a: shared cache: head end=26880 key=ff73fd54/a97e6e96 (turn=26880 every=16384 parts=24)
b: shared cache: head found at 26880 for 26945 tokens (key=ff73fd54/a97e6e96, probes=1)
b: shared cache: read 26880 tokens back in 5315.7 ms
b: conversation cache: restored 26880 tokens (live) in 130.7 ms
a: 15.1 s   b: 6.8 s
```

So the default span now produces a head on a single-turn conversation, and another engine resumes from it.

(One packaging detail for anyone doing this: the component validates `engine-component.json`, so a freshly built binary
has to be written back into that manifest's `strata` entry - size and sha256 - or `strata launch` refuses it.)

## Memory: 36 requests over 12 sessions, no growth

Six "users", two sessions each, three turns per session, 10.7 K to 15.2 K tokens per request, LMCache on:

```
start 17:34:39  engine a 43 GiB  engine b 46 GiB   cgroup 127 GiB
#36   17:38:33  engine a 44 GiB  engine b 43 GiB   cgroup 126 GiB
store: 1109-1365 objects, 5.3-6.5 GiB (L1 cap 8 GiB, evicting)
```

Engine RSS moves by a couple of GiB and comes back down; the store sits against its cap and evicts.  No leak here.

What *is* tight: the container's cgroup limit is 128 GiB and two engines of this model already hold 87-89 GiB, with the
68 GB of model files behind them as page cache.  That is the "server ran out of memory" shape - a budget problem, not
a leak: 2 x IQ2_XS does not fit comfortably in 96-128 GiB.

## Where the model should live

`/data` on this host is a loop image (xfs on a file), the container's own disk is the NVMe:

```
dd if=<gguf> of=/dev/null bs=1M iflag=direct      /data  556 MB/s
dd if=/dev/zero of=/bench.bin bs=1M oflag=direct  /     824 MB/s (write)
dd if=/bench.bin of=/dev/null bs=1M iflag=direct  /     3.1 GB/s (read)
```

With `/data/Strata-data` symlinked to `/models/Strata-data` on the container disk, a cold read of the 67 GB of model
files drops from ~2 minutes to ~22 seconds.  Warm restarts still take ~120 s per engine (down from ~150 s): the rest is
CUDA context, expert cache and the HTTP server, not the disk.  `tools/lmcache/vast-onstart.sh` now creates that link
*before* the first download, so nothing is ever copied twice.
