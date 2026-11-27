# BioCLIP 2 batching benchmark

## Reproduce the benchmark

Prepare the [reference tensors](../bioclip-2-validation.md#encoder-reference) and [build the dynamic CPU VMFB](../bioclip-2.md#build-the-cpu-vmfb).

For a GPU experiment, compile the dynamic MLIR bytecode with the backend's target
options. Set `LUMI_TEST_STATIC_VMFB` to the batch-one
VMFB and `LUMI_TEST_VMFB` to the dynamic VMFB. With the same reference
environment, run the shape accuracy test and the queue benchmark:

```sh
cargo test --release --test bioclip_reference bioclip_dynamic_shapes -- --ignored --nocapture
cargo test --release --test bioclip_reference bioclip_dynamic_batching -- --ignored --nocapture
```

The benchmark compares one and eight concurrent callers, with at most one
outstanding request per caller and a 2 ms batching window. It reports images
per second, p50/p95 request latency, observed batch sizes and embedding error.
`LUMI_TEST_BATCH_SAMPLES` optionally limits the number of reference images.

## Results

Local 8-caller results in images per second from the initial Apple Silicon
experiment, using the decomposed IREE export and one model session per workload:

| Backend | Samples per workload | Static b1 | Dynamic max 1 | Dynamic max 4 | Dynamic max 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 16 | 0.50 | 0.76 | 1.57 | 1.87 |
| Metal | 40 | 3.45 | 2.21 | 2.13 | 2.12 |

CPU passed the accuracy tests for batch sizes 1–8 and for all queue workloads.
The Metal dynamic export missed the accuracy gate. In the max-8 queue run its
minimum cosine was 0.999634 and its maximum relative L2 error was 2.71%.
