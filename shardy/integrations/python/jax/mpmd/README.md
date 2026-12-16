<!-- Copyright 2025 The MPMD Authors.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
============================================================================== -->

# Shardy MPMD (JAX integration)

JAX frontend for Shardy MPMD (Multiple Program, Multiple Data) partitioning.

## Development Setup

Requires Python `>=3.11` and `jax`/`jaxlib >= 0.8.0` (with `_sdy_mpmd` support).

1.  **Clone the repository and navigate to the package directory:**

    ```bash
    git clone https://github.com/openxla/shardy.git
    cd shardy/shardy/integrations/python/jax/mpmd
    ```

2.  **Create and activate a virtual environment:**

    ```bash
    python3 -m venv sdy_venv
    source sdy_venv/bin/activate
    ```

3.  **Install the package in editable mode with dev dependencies:**

    ```bash
    pip install -e '.[dev]'
    ```

4.  **Run unit tests:**

    ```bash
    pytest -s jit_test.py
    ```

## Usage

Here is a 2-stage pipeline example that lowers an MPMD program on 8 host CPU
devices (see `jit_test.py` and `test_utils.py` for more setup examples, and the
historical
[MPMD RFC notebook](https://github.com/openxla/shardy/blob/main/rfcs/2025-06-18-mpmd-rfc-read-only-colab.ipynb)
for background):

```python
import os

os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=8'

import jax
import jax.numpy as jnp
import numpy as np
from shardy.integrations.python.jax import mpmd


def mpmd_hello_world():
  # 1. Define the MPMD function with named computations.
  def mpmd_fn(w1, w2, x):
    stage1 = mpmd.named_computation(lambda a: a @ w1, name='stage1')(x)
    stage2 = mpmd.named_computation(lambda a: a @ w2, name='stage2')(stage1)
    return stage2

  # 2. Build a 2-mesh topology (4 devices per mesh) and config.
  devices = np.array(jax.devices())
  topology = {
      'mesh1': jax.sharding.Mesh(devices[:4], ('x',)),
      'mesh2': jax.sharding.Mesh(devices[4:], ('x',)),
  }
  mpmd_config = mpmd.make_config(
      topology,
      {'stage1': 'mesh1', 'stage2': 'mesh2'},
  )

  # 3. Lower the MPMD function to MLIR.
  lowered: mpmd.Lowered = mpmd.jit(mpmd_fn, mpmd_config).lower(
      np.ones((3, 5), dtype=jnp.float32),
      np.ones((5, 7), dtype=jnp.float32),
      np.ones((10, 3), dtype=jnp.float32),
  )
  print(lowered.as_text())

  # 4. Compile and run (requires a multi-mesh runtime backend).
  # compiled = lowered.compile()


mpmd_hello_world()
```

## Key APIs

-   **`mpmd.named_computation`**: Attaches a name to a JAX sub-computation so
    it can be assigned to a mesh (and optional pipeline stage) in `make_config`.
-   **`mpmd.named_tensor`**: Attaches a name to an intermediate tensor for
    explicit mesh assignment.
-   **`mpmd.make_config`**: Builds an `mpmd.Config` binding computation and
    tensor names to meshes in a `Topology`, along with optional
    `name_to_stage_assignment`, `input_mesh_assignment`,
    `output_mesh_assignment`, `partitioning_options`,
    `read_input_output_mesh_from_shardings`, and `pipeline_schedule`.
-   **`mpmd.jit`**: Traces, lowers, and partitions an MPMD function using
    Shardy MPMD and SDY propagation (supporting `in_shardings`, `out_shardings`,
    `donate_argnums`, `keep_unused`, and `override_func_name`).
-   **Additional primitives**: `mpmd.broadcast`, `mpmd.reduce`, `mpmd.call`,
    `mpmd.fori_loop`, and `mpmd.enumerated_for`.
-   **Pipeline schedules**: `pipeline_registry.get_pipeline_schedule(...)`
    (imported via
    `from shardy.integrations.python.jax.mpmd import pipeline_registry`; for
    example `'ONE_FWD_ONE_BWD'`, `'GPIPE'`, `'CIRCULAR'`, `'ZERO_BUBBLE_H1'`,
    etc.) and custom merge rules via `mpmd.FragmentInfo` /
    `mpmd.FragmentMergeRule`.
