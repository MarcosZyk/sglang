# Startup failure receipt

This A3B model load failed before any request or timing sample. The SGLang scheduler terminated with SIGBUS while constructing `load_snapshot.py` IPC channels (line 336); the runner reported `Server exited during startup: 1`.

The container's `/dev/shm` was 8.0 GiB of 8.0 GiB used. A read-only scan found 32 owned `deepspeed_allreduce_buffer_*` files totaling 8,588,202,604 bytes, with no live file descriptor. [The cleanup receipt](../shm_cleanup_20261130T023248Z.json) records their removal. Afterwards `/dev/shm` had about 8.0 GiB free and the next model load succeeded.

The complete local server log is retained on the Mac and AMX server but omitted from Git because it includes the full SGLang launch argument dump. Its SHA-256 is `64c56d870213ef6f7dab0a15b13de393c345be77f98287a64a653714721b4d49`.
