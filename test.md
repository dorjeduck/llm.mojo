## Test

To perform tests on the ported Mojo code, execute the following command:

```bash
pixi shell
mojo test_gpt2.mojo
```

This script is a Mojo port of the original `test_gpt2.c`, created by Andrej. and replicates the testing functionality from the C version.

### Details

The testing process involves loading the `gpt2_124M_debug_state.bin` file and running a forward pass to compare the computed logits and loss with the reference values obtained from the PyTorch implementation. Additionally, the test performs 10 iterations of training using the Adam optimizer to verify that the losses match those computed by PyTorch.

### Outcomes

When running the test, the logits, the loss and the 10 training losses match the PyTorch results within the specified accuracy range. The parameter gradients do not: all 16 gradient tensors exceed the tolerance. Karpathy's `test_gpt2.c` fails the same way on the same `gpt2_124M_debug_state.bin`, with nearly identical differences, so the mismatch points to the reference gradients in that file rather than to the Mojo port.

### Conclusion

The gradient discrepancies are noted; since the C version shows the same ones, they do not reflect a decrease in quality. The primary indicator of model performance, the training losses, aligns closely with the PyTorch benchmarks. This consistent alignment verifies the reliability and precision of the Mojo implementation, affirming its functional equivalence with the original C version.
