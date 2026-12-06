# vast.ai: what this image needs from the platform

Everything here was learned the hard way on 2026-12-06, running `ghcr.io/weinook/strata-lmcache` on a 2xRTX 3090
instance.  Each item cost a failed instance or an hour.

## The image

1. **The image must contain `$HOME`.**  vast layers a bootstrap step on top of the image that runs
   `echo 'PS1=...' >> ~/.bashrc` *while building*, before any volume is mounted.  With `ENV HOME=/data/home` and no
   `/data/home` in the image the build fails (`exit code 2`) and the instance never starts.  `RUN mkdir -p /data/home`
   in the image is the fix; `-e HOME=/root` does **not** help, because that is a run-time flag and the failure is at
   build time.

2. **Build for compute 13 or rent a host with Max CUDA >= 13.**  The cuda13 image needs driver 580+; a host advertising
   Max CUDA 12.4 will fail at engine start.

## The on-start script

3. **It must never return.**  When the main process exits the instance goes Offline about ten minutes later, with no
   log to say why.  End it with `sleep infinity`.

4. **Print to stdout as well as to a file.**  Anything written only to `/data/logs/*` is invisible from the console;
   `exec > >(tee -a log) 2>&1` keeps both.

5. **Give the first engine more than 30 minutes to come up.**  A 68 GB model on a 340 Mb/s line takes ~35 minutes; the
   next engine started early sees a `.part` file and dies with "a file that setup needs is missing".

6. **Keep the startup logic in the repository**, and have the template fetch it:
   `curl -fsSL https://raw.githubusercontent.com/.../vast-onstart.sh | bash`.  Then a fix is a push plus a restart - no
   image rebuild, no instance redeploy, no second model download.

## Disks

7. **`/data` is not the fast disk.**  In this container `/data` was `/dev/loop8`, an xfs image on the host: 556 MB/s
   sequential read.  The container's own overlay (the volume you rented) is the NVMe: 3.1 GB/s read, 824 MB/s write.
   Put the model files on `/` and symlink `/data/Strata-data` to them - engine start drops from ~2.5 minutes to ~20
   seconds, and the page cache no longer competes with the loop image.

8. **The 200 GB you rent is the container disk** (`/`), not `/data`.  A model that lands in `/data` also disappears when
   the instance is destroyed, and the volume shows "1 GB used" while 68 GB sits somewhere else.

## Memory

9. **The cgroup limit is the offer's RAM, while `/proc/meminfo` shows the whole host.**  On a 2x3090 box: 188 GiB
   visible, 128 GiB allowed.  Two engines of a 68 GB model already hold ~87 GiB before the page cache, so the instance
   runs against its ceiling.  Two engines of this model need 128 GiB+, or one engine per instance.

## Getting in

10. **There are no SSH keys until you add one**, and the console session drops often - expect to log in again.

11. **SSH is a tmux wrapper.**  `ssh -p PORT root@host 'command'` does not run the command; it attaches a tmux session
    and swallows the argument.  What works is piping the commands into the session:

    ```
    printf 'nvidia-smi\ndf -h /data\n' | TERM=xterm ssh -tt -p PORT root@host
    ```

    `TERM` matters: with `TERM=dumb` the wrapper dies with "terminal does not support clear".

12. **vast's domains may not be reachable from a shell** even when the console works in the browser.  An HTTP CONNECT
    proxy on `127.0.0.1:10808` is enough to tunnel SSH (`ssh -o ProxyCommand='python connect.py %h %p'`).

## Money

13. **Downloading a model is billed at ~$0.02/GB.**  68 GB is ~$1.40 - more than an hour of the GPU.  Download once,
    keep it on the instance, and never let a re-created instance fetch it again if you can avoid it.

14. **Error and Offline instances still cost disk.**  Destroy them.

## If you rebuild the engine inside the instance

15. The toolkit is not in the runtime image: `cuda-keyring` + `cuda-toolkit-13-0` (4.9 GB, nvcc lands in
    `/usr/local/cuda-13.0/bin`, not on `PATH`), plus `cmake ninja-build build-essential`.  A `86-real` build of the
    engine takes ~3 minutes on 48 cores.

16. **The component validates `engine-component.json`.**  A freshly built binary has to be written back into that
    manifest's `strata` entry - both `bytes` and `sha256` - or `strata launch` refuses it with "the engine package
    failed its integrity check".
