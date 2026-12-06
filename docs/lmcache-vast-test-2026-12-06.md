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
