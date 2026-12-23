# Pinned llama.cpp GGML CPU source

Repository: https://github.com/ggml-org/llama.cpp
Tag: b13598
Commit: a1798caa4710c4e0a59bdad63f2e8aae69e1b65f

ggml-b13598.tar.gz contains the **unmodified ggml/ subtree** from git archive.
Uncompressed archive SHA256: 31526befe38a3ebd7250237086a4cb7fd0fcbe4b65acbf72c90c946d4d3fc93a
CPU ops.cpp SHA256: 32189d9b1242cc2dd504a983cedcf8845ec1567526062ded2ff61e88f439b7a8

The complete GGML subtree preserves the original SIMD functions, graph scheduler,
threadpool, normalization and cast kernels. Extract/build only in Docker via
native/build_llama_cpp.py. The adapter changes tensor bindings and persistent
workspace management; it does not rewrite the recurrence or task decomposition.
LICENSE is the upstream MIT license. Generated source and binaries stay in build/.
