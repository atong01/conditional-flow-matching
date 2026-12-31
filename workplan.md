| Step | What to use | Goal before continuing |
|---|---|---|
| **1. Train on images** | [MNIST notebook](https://github.com/atong01/conditional-flow-matching/blob/main/examples/images/mnist_example.ipynb) | Run training and generation, understand the matcher, network, loss and solver |
| **2. Explore distribution transport** | [2D comparison notebook](https://github.com/atong01/conditional-flow-matching/blob/main/examples/2D_tutorials/model-comparison-plotting.ipynb) | Compare CFM, OT-CFM and SB-CFM, inspect generated distributions and trajectories |
| **3. Examine biological data handling** | [Single-cell notebook](https://github.com/atong01/conditional-flow-matching/blob/main/examples/single_cell/single-cell_example.ipynb) | Understand how cell matrices enter training and how predictions are evaluated |
| **4. Train your baseline** | Your own training script importing `torchcfm` | Train SB-CFM from untreated to treated CyTOF distributions |
| **5. Extend your model** | Your own architecture and objectives | Compare your changes against the established baseline |

These notebooks are provided in the repository. [github.com](https://github.com/atong01/conditional-flow-matching?utm_source=chatgpt.com)

**For step 4, use:**

| Component | Your implementation |
|---|---|
| Matcher | Import `SchrodingerBridgeConditionalFlowMatcher` unchanged |
| Network | Start with their vector-data network, configure dimensions for your marker count |
| Training source | Untreated cells |
| Training target | Unpaired treated cells |
| Preprocessing | Same marker order and transformation, fit any scaling on training data |
| Evaluation split | Hold out biological samples or replicates when available |
| Evaluation | Marker distributions, marker dependencies, basal/classical proportions |
| Inference | Start from held-out untreated cells and generate predicted treated cells |

**First establish SB-CFM with ODE inference. Then add score learning and stochastic inference through [SF]²M if you want multiple possible outcomes for the same starting cell.** The repository distinguishes these two formulations. [github.com](https://github.com/atong01/conditional-flow-matching/blob/main/README.md?plain=1\&utm_source=chatgpt.com)