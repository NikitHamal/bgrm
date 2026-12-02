# Data, licences, and the Nepal gap

## What is in the prepared stores (`scripts/prepare_data.py`)
| source | size | licence (as stated by the host) | use |
|---|---|---|---|
| AISegment matting-human (Kaggle `laurentmih/aisegmentcom-matting-human-datasets`) | 34,427 half-body portraits 600x800 + alpha | MIT (per dataset ninja / GitHub); original images from Flickr/Baidu/Taobao - **provenance of source photos is murky** | train + val (split by session group hash) |
| tapakah68/matting-hairfaces | 20 pairs | CC BY-NC-ND 4.0 | OOD eval only |
| maadaa single-person portrait matting samples | 6 pairs | CC BY-NC-SA 3.0 IGO | OOD eval only |
| COCO val2017 (9k portrait crops after cap) + DTD textures | 10.6k source images | CC BY 4.0 (COCO annots) / per-image Flickr licences; DTD research licence | **backgrounds only** (never labels) |
| P3M-10k (optional adapter `--p3m-dir`) | 9,421 + 500 | MIT | train if downloaded (Google Drive, not fetched here) |
| `u8888u/birefnet-portrait-hrmatting` (Kaggle) | BiRefNet checkpoint, **licence unknown** | unknown | *not used*; candidate pseudo-label teacher once cleared |
| CelebAMask-HQ matting masks (Kaggle `morph1max`) | 30k masks, **no images** | n/a | unusable as downloaded |

**Before shipping weights commercially**: resolve (a) the AISegment source-photo provenance, (b) NC/ND sets stay eval-only,
(c) record the final licence decision here. Nothing in this repo asserts the trained weights are cleared for commercial use.

## The Nepal gap (the part no download fixes)
There is no open, labelled Nepali ID-photo matting dataset. To make "built for Nepal" true:
1. **Collect with consent** (written school + guardian consent; photos stay on school devices unless explicitly donated). Target
   >= 1,500 students across >= 20 schools / 5+ provinces; mix of phone cameras, indoor/outdoor, uniforms, topi, glasses, curly/oily/long
   hair, dark skin-tone and low-light coverage, children aged 5-18.
2. **Label cheaply**: run the best available teacher (BiRefNet-portrait / RMBG once licence-cleared) -> human fix only the unknown band
   in a brush tool; store `images/<id>.jpg` + `alphas/<id>.png`. Then `python scripts/prepare_data.py --custom-dir <dir>` (weighted x1 and
   `p_real` samples keep real conditions).
3. Hold out **whole schools** as the test set (`NepID-Bench`), never train on it, report per-skin-tone/per-school metrics.
4. Face-blurred training copies (P3M-style privacy-preserving training) are acceptable for training and avoid storing identifiable faces.

## Synthetic domain adaptation (already in `gpu_aug.py`)
Flat/gradient studio colours (white/blue/red...), school-yard/wall photos (COCO/DTD), camouflage backgrounds near clothing/hair colour,
distractor people (alpha target 0), hand-held phone degradations (noise, defocus, down-up blur, exposure/white-balance errors, vignette),
true-foreground colour via Blur-Fusion so composites have no old-background fringe.
