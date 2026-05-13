# Pi0 Attention Visualization (Mock Inference)

> A bilingual (中文 / English) web report explaining how the
> attention-extraction pipeline of Physical Intelligence's **Pi0**
> vision-language-action model was mocked so that the visualization
> code can be developed and run on a CPU-only laptop without any
> model weights.

## 🌐 Live demo

**https://huangqm1234.github.io/pi0-attention-viz/**

Click the **中文 / EN** toggle in the top-right corner to switch the
report language (preference is saved in `localStorage`).

## 📄 What's inside

| File | Purpose |
|------|---------|
| [`index.html`](./index.html)          | Bilingual web report (CN ⇄ EN toggle) |
| [`attention_viz.png`](./attention_viz.png) | Final 6-panel attention visualization |
| [`diagrams/`](./diagrams/)            | 7 intermediate-state diagrams referenced from the report |

## 🧠 What the project is about

`openpi` ([physical-intelligence/openpi](https://github.com/Physical-Intelligence/openpi))
is the open-source release of **Pi0**, a ~2.3 B-parameter
vision-language-action (VLA) robot model.
Running real Pi0 inference needs **8 GB+ VRAM**, which makes iterating
on attention-visualization plumbing slow and heavy.

This project **monkey-patches** the two `__call__` sites where real
inference happens —
[`src/openpi/models/gemma.py:228`](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/gemma.py#L228)
and
[`src/openpi/models/siglip.py:88`](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/siglip.py#L88)
— replacing the `softmax` step with a shape-correct **random tensor**.
Flax's `@nn.compact` mechanism then skips parameter allocation entirely,
so the visualizer runs in **10–30 seconds on a CPU** and produces an
attention figure whose shapes match what a real Pi0 forward pass would
produce.

The web report walks through:

1. Pi0's architecture and the 867-token sequence layout
2. What "attention" actually is (Q · Kᵀ → softmax → · V)
3. Where in the openpi codebase inference happens
4. **5 distinct attention behaviours** Pi0 contains
   (MHSA, multi-expert GQA, prefix-LM masking, KV-cache, LoRA)
5. **3 model-loading paths** and why the mock can bypass all of them
6. How the monkey-patch is wired in
7. Tensor-shape reference tables
8. Reading the figure + intermediate-state visualizations of the extraction pipeline
9. The 6-panel output figure
10. How to run the source script yourself

Every section is fully bilingual (Chinese above, English below — toggleable).

## 🔁 Source code

The mock script and diagram generator live in the parent project
([openpi fork](https://github.com/Huangqm1234/openpi) — TODO link
once published):

| File | Purpose |
|------|---------|
| `mock_viz.py`            | Patches `gemma.Attention.__call__` and `siglip.Encoder1DBlock.__call__`, runs them via real Flax dispatch, saves `attention_viz.png` |
| `generate_diagrams.py`   | Produces the 7 intermediate-state PNGs in `diagrams/` |
| `build_report.py`        | (legacy) Generates a PDF version of the same content |

## 🛠 Local run

```bash
conda create -n openpi_mock python=3.11 -y
conda run -n openpi_mock pip install "jax[cpu]" "flax==0.10.2" \
    "numpy<2.0.0" einops "jaxtyping==0.2.36" beartype \
    "ml_collections==1.0.0" matplotlib
cd /path/to/openpi
conda run -n openpi_mock python mock_viz.py
```

Completes in 10–30 s on a CPU; outputs `attention_viz.png`.

## 📜 License

MIT for the visualization scripts and report. The underlying openpi
code is © Physical Intelligence (Apache 2.0).
