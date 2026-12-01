# deep-learning-from-scratch-stable-diffusion

Building a deep learning library from scratch, from matrix multiplication to diffusion models, following [fast.ai Part 2](https://course.fast.ai/Lessons/part2.html).

## Notebooks

| Notebook | Lesson | What's inside |
|---|---|---|
| [stable_diffusion.ipynb](stable_diffusion.ipynb) | 9 | Stable Diffusion pipeline: CLIP text encoder, VAE, U-Net, scheduler, classifier-free guidance |
| [DiffEdit (paper replicating)](DiffEdit(paper_replicating).ipynb) | 11 | Implementing the DiffEdit paper from scratch |

---

## DiffEdit: editing images with text prompts

Implementation of [DiffEdit (Couairon et al., 2022)](https://arxiv.org/abs/2210.11427) using Stable Diffusion v1.4.

You give a photo plus two prompts, e.g. *"a dog sitting on the grass"* → *"a cat sitting on the grass"*. The model **finds the part of the image to change by itself** and leaves everything else untouched. No hand-drawn mask is needed.

![girl with hat to girl with cowboy hat](hat->cowboy_hat.png)
![tea to hot chocolate](tea->hot_chocolate.png)

### How it works
1. **Find the mask.** Add noise to the image and ask the U-Net to predict that noise twice: once with the reference prompt, once with the target prompt. Where the two predictions **disagree** is the area to edit. This is averaged over several noise samples, smoothed, and thresholded.
2. **Noise the image** partway (controlled by `strength`).
3. **Masked denoising.** Denoise with the target prompt, but at every step paste the original image back **outside the mask**, so only the masked area changes.

### Results

| Image | Edit | Result | Note |
|---|---|---|---|
| Dog | dog → cat | ✅ | needed a low threshold (0.05–0.1) |
| Tea | tea → hot chocolate | ✅ | cup, saucer and table unchanged |
| Shepherd | person → sheep | ✅ | |
| Beret | beret → bowler hat | ✅ | worked at strength 0.5 |
| Beret | colour change only | ❌ | colour-only edits give a weak mask |

![dog to cat](dog->cat.png)

### What I learned
- **Threshold is the most important setting.** The difference map is brightest where the prompts differ most (a dog's face), so a high threshold only catches the face. Too low and it leaks into the background.
- **Object and texture changes work, colour changes don't.** "Tea → hot chocolate with whipped cream" works; "tea → black coffee" doesn't, because the model predicts nearly the same noise for both.
- **Small objects are hard.** The mask is made at 64×64 latent resolution, so small regions are only a few pixels. Edges (like a cup rim) light up more than the area itself.
- **Stray blobs.** Background texture adds noise to the mask; keeping only the largest connected region fixes it.
- **Strength vs. surroundings.** Higher strength allows bigger shape changes, but with a large mask it also alters nearby areas.

### Differences from the paper
- The paper uses **DDIM inversion** to noise the image; I used the simpler `scheduler.add_noise`.
- The paper uses threshold 0.5; I found the best value depends on the image (0.05–0.3).

### Run it
Open the notebook in Colab with a T4 GPU (Runtime → Change runtime type) and run all cells.
The pure Python timing on 120,000 points takes a few seconds.

---
## K-means on the GPU (Lesson 12 homework)

Task: implement a clustering algorithm on the GPU and compare its speed with a pure Python / CPU version.

![K-means results](k-means.png)

### Three versions
| Version | How it works |
|---|---|
| Pure Python | loops over every point and every centroid |
| PyTorch CPU | **broadcasting**: computes all point-to-centroid distances in one tensor operation |
| PyTorch GPU | same code as the CPU version, with the data moved to the GPU (`.cuda()`) |

### Speed (120,000 points, 6 clusters, 10 iterations)
| Version | Time | Speed-up |
|---|---|---|
| Pure Python | 2162 ms | 1× |
| PyTorch CPU | 231 ms | 9× |
| PyTorch GPU | 7.6 ms | **285×** |

### What I learned
- **Small data → GPU/PyTorch isn't faster.** On 1,500 points, PyTorch was slower than plain Python, because start-up overhead was bigger than the actual work.
- **Big data → huge speed-up.** Broadcasting removes Python loops (9×), and the GPU computes all distances in parallel (another 30×).
- **Timing the GPU needs `torch.cuda.synchronize()`**, because GPU work runs in the background, plus a warm-up run first.
- **K-means can get stuck (local minimum).** A bad random start split one cluster and merged two others, so only 4 of 6 were found.
- **Fix: restarts.** Running 10 times and keeping the run with the lowest total distance found all 6. On the GPU, 10 restarts still beat a single pure Python run.
