# Shardy

Shardy is an MLIR-based tensor partitioning system for all dialects. Built from
the collaboration of both the [GSPMD](https://arxiv.org/abs/2105.04663) and
[PartIR](https://arxiv.org/abs/2401.11202) teams, it incorporates the best of
both systems, and the shared experience of both teams and users.

Shardy is designed to be dialect agnostic and provide extensive user control and
debuggability features. It includes an axis-based sharding representation, a set
of compiler APIs, sharding propagation, an MLIR-based SPMD partitioner, and an
MPMD partitioning dialect and pass pipeline.

## Documentation

Official Documentation: <https://openxla.org/shardy>

See the [docs](docs/) directory for details, including the
[Overview](docs/overview.md), [SPMD partitioner](docs/spmd_partitioner.md),
[Shardy MPMD overview](docs/mpmd/overview.md), and
[Use Shardy from JAX](docs/getting_started_jax.ipynb).

## Status

Shardy is the default sharding propagation system in JAX and is integrated into
XLA. The MLIR-based SPMD partitioner is ready for use, and Shardy also includes
the MPMD dialect, pass pipelines, and JAX MPMD integration. The core SDY and
MPMD dialects, C bindings, and Python IR bindings are functional (note that
standalone Bazel tests for the Python bindings are not yet enabled in GitHub
CI).

## Contacts

Currently we are not accepting contributions directly to the GitHub repository.

If you still wish to contribute, please contact the maintainers at
`maintainers@openxla.org`. For bug reports, feature requests, and community
discussions, use
[GitHub Issues](https://github.com/openxla/shardy/issues) or join the
[OpenXLA Discord](https://discord.gg/ZKXq7b3V8A).

## Build instructions

Here is how to build the Shardy repository on Linux or macOS:

1.  Bazel is our primary build tool. Install
    [Bazelisk](https://github.com/bazelbuild/bazelisk#installation) so that it
    automatically selects the Bazel version pinned in
    [`.bazelversion`](.bazelversion) (`7.7.0`):

    ```sh
    # On macOS
    brew install bazelisk

    # On Linux, follow the Bazelisk installation instructions linked above
    # (for example, downloading the release binary to /usr/local/bin/bazel).
    ```

2.  Clone the Shardy repo:

    ```sh
    git clone https://github.com/openxla/shardy
    cd shardy
    ```

3.  Update the
    [Bazel lockfile](https://bazel.build/versions/7.7.0/external/lockfile), if
    necessary:

    ```sh
    bazel mod deps --lockfile_mode=update
    ```

4.  Build Shardy:

    ```sh
    bazel build -c opt --lockfile_mode=error shardy/...
    ```

5.  Verify the build by running the test suite:

    ```sh
    bazel test -c opt --test_output=errors shardy/...
    ```

## Using Shardy with JAX

For a tutorial on using Shardy in JAX, see
[Use Shardy from JAX](docs/getting_started_jax.ipynb).

To build JAX with a local checkout of Shardy, follow the
[JAX instructions for building jaxlib with a modified XLA repository](https://docs.jax.dev/en/latest/developer.html#building-jaxlib-from-source-with-a-modified-xla-repository)
and pass `--override_repository=shardy=/path/to/local/shardy` as a Bazel build
option to override XLA's pinned Shardy commit.
