"""Install the bounded CPU pool before SGLang constructs or loads the model."""
import os
if os.environ.get('AMX_POOL_PROFILE') == '1':
    import pool_runtime
    pool_runtime.install_allocator()
    import profile_runtime
    profile_runtime.install()
elif os.environ.get('AMX_POOL_SERVING') == '1':
    import pool_runtime
    pool_runtime.install_allocator()
    import serving_runtime
    serving_runtime.install()
