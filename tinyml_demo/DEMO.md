# SIGE + SDXL Demo

**Video:** a recording of this demo is [here](https://www.dropbox.com/scl/fi/3t9f0g4ze5xdhepyvn1dn/tinyml_demo.mp4?rlkey=pwkkff0qcr9tcigxin7v3yezj&st=pckfp9pg&dl=0).

`demo.ipynb` applies one edit to an image with standard (dense) SDXL and with SIGE-SDXL. It reports how much faster SIGE runs and how closely its output matches dense SDXL.

## Requirements

- An NVIDIA GPU. SIGE's sparse kernels are CUDA-only and run in fp32.
  - 24 GB or more (A100, H200, RTX 4090): works with default settings.
  - 12–16 GB (e.g. RTX 5070 Ti Laptop): set `LOW_MEMORY = True`.
- SIGE installed and the SDXL dependencies, as in the [main README](../README.md):

  ```bash
  pip install -e ..         # from the tinyml_demo/ folder; builds SIGE's CUDA kernels
  pip install diffusers transformers accelerate lpips matplotlib jupyter
  ```

- About 7 GB of disk space for the SDXL base weights, which download automatically on the first run.

## Running the demo

From the `tinyml_demo/` folder:

```bash
jupyter notebook demo.ipynb
```

Run the cells in order. The settings are in the first code cell:

| Setting | Default | What it does |
|---|---|---|
| `PROMPT` | cabin by a lake | Prompt used to generate the original image and to guide the edit |
| `EDIT_RATIO` | `0.05` | Target fraction of the image covered by the brush stroke |
| `SEED` | `0` | Controls the original image and the stroke's shape and position |
| `LOW_MEMORY` | `False` | Keeps the text encoders on the CPU and offloads the VAE; needed on GPUs under 24 GB |
| `INIT_IMG_PATH`, `EDITED_IMG_PATH` | `None` | Optional paths to your own original and edited images, which must be the same size |

All other settings match the paper: 512×512, DDIM with 50 steps, strength 0.8 (40 denoising steps), guidance 5.0, and conv/attention tile sizes of 6/4.

## What to expect

**Runtime:** about 1–2 minutes to load the model, a few seconds for the efficiency measurement, and a few minutes for the three full edits (longer on laptop GPUs).

**Step 3** shows the original image next to the edited input (the original with a colored stroke painted on it).

**Step 4** prints a table like this one, from an A100 with `EDIT_RATIO = 0.05`:

```
Measured edit size: 5.9% of pixels

config              GMACs  MACs red.     latency (ms)   speedup
dense                1589      1.00x     180.5 ±  0.2     1.00x
sige_conv            1303      1.22x     175.2 ±  0.2     1.03x
sige_conv_attn        502      3.16x      87.2 ±  0.1     2.07x
```

- **GMACs** and **latency** are for one U-Net call on the edited image, including both classifier-free guidance branches. SIGE's one-time cache-filling pass on the original image is not included in the timing.
- The **measured edit size** is slightly larger than `EDIT_RATIO` because the stroke has a soft edge.
- **MACs** are the same on every GPU, but **latency and speedup** are not. For the same edit, the RTX 5070 Ti Laptop gives about 1.6×, and the H200 gives less than the A100. Laptop timings can vary noticeably between runs.

**Step 5** shows five images: the original, the edited input, and the outputs of dense SDXL, SIGE (conv), and SIGE (conv+attn). Each output is labeled with its latency, and the SIGE outputs also show PSNR and LPIPS compared with dense SDXL. At a 5% edit, expect roughly 30–34 dB PSNR and LPIPS around 0.01–0.03, which means the outputs look nearly identical. Small pixel differences come from numerical drift over the 40 denoising steps.

The slides in `SIGE_SDXL_image_tables_by_GPU.pptx` show our image results on all three GPUs.

## Things to try

- **Change the edit size.** With `EDIT_RATIO = 0.01`, SIGE (conv+attn) reaches roughly 1.8–2.3× and its output is almost identical to dense (above 45 dB PSNR). At `0.4`, the speedup is close to 1×.
- **Compare conv-only and conv+attn.** Sparsifying only the convolutions barely helps, because about three quarters of SDXL's computation is in its transformer blocks.
- **Use your own edit.** Save an image and a copy with your edit painted on, then set `INIT_IMG_PATH` and `EDITED_IMG_PATH`.

## Troubleshooting

- **`CUDA out of memory`:** set `LOW_MEMORY = True` and restart the kernel.
- **Step 5 is very slow on a 12 GB GPU:** this happens when the fp32 U-Net and SIGE's caches don't fit in memory. Make sure `LOW_MEMORY = True` and close other GPU programs.
- **Image size errors:** your images must be the same size and a multiple of 64.
