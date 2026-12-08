# CTE Python Bindings Tests

This directory contains tests for the CTE (Context Transfer Engine) Python bindings.

## Test Files

### 1. `test_bindings.py`
Example-driven test suite demonstrating MCP (Model Context Protocol) integration patterns.

**Purpose**: Educational and integration testing
**Features**:
- Context bundle operations (PutBlob)
- Context query operations (GetContainedBlobs, GetBlob, GetBlobSize)
- Context delete operations (DelBlob)
- Runtime initialization patterns
- Error handling examples

**Usage**:
```bash
# Run with runtime initialization
python3 test_bindings.py

# Run without runtime initialization (external runtime)
CLIO_X=0 python3 test_bindings.py
```

## Environment Variables

### Required for Runtime Initialization

- `CLIO_X`: Set to `1` to enable runtime initialization (default: `1`)
- `CLIO_X`: Path to CTE configuration YAML file

### Optional

- `CLIO_X`: Path to Module repository (auto-detected from module location)
- `LD_LIBRARY_PATH`: Library search path (auto-configured to include Module directory)

## Configuration File

Both tests require a valid CTE configuration file (YAML format). Example minimal config:

```yaml
compose:
  - mod_name: clio_cte_core
    pool_name: clio_cte
    pool_query: local
    pool_id: 512.0

    targets:
      neighborhood: 1
      default_target_timeout_ms: 30000
      poll_period_ms: 5000

    storage:
      - path: "ram::cte_ram_tier1"
        bdev_type: "ram"
        capacity_limit: "16GB"
        score: 0.0

    dpe:
      dpe_type: "max_bw"
```

## Running Tests in Development

### From Build Directory

```bash
cd /workspace/build

# Set config path
export CLIO_X=/workspace/context-transfer-engine/test/unit/adapters/adios2/cte_config.yaml

# Run example tests
python3 /workspace/context-transfer-engine/wrapper/python/test_bindings.py

# Run unit tests with pytest
pytest /workspace/context-transfer-engine/wrapper/python/test_cte_async.py -v
```

### From Source Directory

```bash
cd /workspace/context-transfer-engine/wrapper/python

# Set config and library paths
export CLIO_X=/workspace/context-transfer-engine/test/unit/adapters/adios2/cte_config.yaml
export LD_LIBRARY_PATH=/workspace/build/bin:$LD_LIBRARY_PATH
export PYTHONPATH=/workspace/build/bin:$PYTHONPATH

# Run tests
python3 test_bindings.py
pytest test_cte_async.py -v
```

## Troubleshooting

### Module Import Errors

If you see `ImportError: No module named 'clio_cte_core_ext'`:

1. Ensure Python bindings are built: `cmake --build /workspace/build --target clio_cte_core_ext`
2. Add build directory to PYTHONPATH: `export PYTHONPATH=/workspace/build/bin:$PYTHONPATH`
3. Check library dependencies: `export LD_LIBRARY_PATH=/workspace/build/bin:$LD_LIBRARY_PATH`

### Runtime Initialization Failures

If runtime initialization fails:

1. Check config file exists: `ls -la $CLIO_X`
2. Verify config syntax is valid YAML
3. Check storage paths are writable
4. Ensure no other runtime instance is running
5. Check logs for detailed error messages

## CI/CD Integration

To integrate these tests in CI/CD:

```yaml
# Example GitHub Actions workflow step
- name: Run CTE Python Tests
  env:
    CLIO_X: 1
    CLIO_X: /path/to/test_config.yaml
    LD_LIBRARY_PATH: ${{ github.workspace }}/build/bin
    PYTHONPATH: ${{ github.workspace }}/build/bin
  run: |
    cd context-transfer-engine/wrapper/python
    python3 test_bindings.py
    pytest test_cte_async.py -v --junitxml=test-results.xml
```

## Documentation References

- [CTE Core API Documentation](https://core.iowarp.ai/docs/cte/api.html)
- [Python Bindings Implementation](core_bindings.cc)
- [Module Development Guide](https://core.iowarp.ai/develop/)
