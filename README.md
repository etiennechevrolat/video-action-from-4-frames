# Video action recognition from 4 frames

My project for the deep learning for computer vision course at École polytechnique (CSC_43M04, spring 2026), done with Alfred Ruscher.

The task is to recognize what someone is doing in a short video ("pulling something from left to right", "pretending to throw something"...) among 33 possible actions, with only 4 frames per video. There were two tracks: without any pretrained model, which is the part I worked on and what this repo contains, and with pretrained models, which Alfred did.

## What I tried

All these models are written and trained from scratch on the 45k training clips. The scores are on the official validation set.

| Model | Idea | Params | Top-1 | Top-5 |
|---|---|---:|---:|---:|
| `model1.2_A` | a 2D CNN on each frame, then a Transformer over the 4 frames | 12.9M | 24.4% | 54.8% |
| `model2_A` | same CNN, but the Transformer sees 196 patches instead of 4 vectors | 17.8M | 22.9% | 53.5% |
| `model5_B` | R(2+1)D convolutions with temporal shift, then a Transformer | 39.8M | 40.6% | 71.9% |
| `model7_A` | a ViT-B pretrained on the challenge videos with a VideoMAE v2 I reimplemented | 86.3M | 40.9% | 73.6% |

Random guessing gives about 3%. With a pretrained V-JEPA 2, Alfred got to 63.8%.

![Validation accuracy against number of parameters](figures/fig_trackA_acc_vs_params.png)

Some things I noticed along the way:

- Giving more tokens to the Transformer didn't help. What helped was letting the convolutions mix frames early, together with more regularization.
- The self-supervised ViT ends up at the same level as `model5_B`, but takes about 5 times longer to train if you count the pretraining.
- When fine-tuning that ViT, layer-wise learning rate decay with warm-up made a big difference: 39% instead of 26%.
- At first I was validating on a random split of the training clips, which gave 54% when the real validation set gave 35%. I then switched to the real one to pick checkpoints, so the scores above are probably a bit optimistic, but much closer to reality.

The [report](docs/report.pdf) has the details for both tracks, and there are also [slides](docs/slides.pdf) in French.

## Running it

You need [uv](https://docs.astral.sh/uv/), a GPU, and the frames from the [original course repo](https://github.com/lucasdegeorge/What_Happens_Next_CSC_43M04_EP_2026), placed in `processed_data/val2/{train,val,test}`.

```bash
uv sync
uv run python src/train.py experiment=model2_A_experiment

# VideoMAE pretraining, then fine-tuning
uv run python src/pretrain_videomae.py experiment=videomae_v2_pretrain
uv run python src/train.py experiment=model7_A_experiment

uv run python src/evaluate.py training.checkpoint_path=best_model.pt
```

`model5_B` starts from a trained `model3_A` (`training.backbone_init_from`). I didn't upload the weights.

The models are in `src/models/`, with one config per experiment in `src/configs/`. The starter code (data loading, baselines, training skeleton) is by Lucas Degeorge.
