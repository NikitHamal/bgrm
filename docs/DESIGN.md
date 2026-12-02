# Design

## Network (`nepmatte/models/nepmatte.py`)
```
RGB(0..255) --normalise--> timm encoder (features_only, strides 4/8/16/32)
  e4 -> 1x1 -> Context(global gate + 7x7 DW + dilated 3x3 DW)            [semantics without a trimap]
  p3 = Fuse(up(p4) ++ e3)  p2 = Fuse(up(p3) ++ e2)  p1 = Fuse(up(p2) ++ e1)       (DSConv fuse blocks, ReLU)
  logit8  = 1x1(p2)  (+3-class trimap logits, aux)            -> deep supervision @1/8
  logit4  = up(logit8) + head4(p1)                            -> @1/4
  stem(RGB, stride 2) detail path ; p0 = Fuse(p1 ++ stem)
  logit2  = up(logit4) + head2(p0)                            -> @1/2
  logit1  = up(logit2) + full(RGB ++ up(p0))   (depthwise in S, dense 3x3 in L)  -> @1/1
alpha = sigmoid(logit1)
```
* Residual heads are zero-initialised, so training starts as an upsampled coarse mask and every stage learns only a correction.
* Presets: S0 MobileNetV3-small (1.0M), S1 MobileNetV4-conv-small (1.4M), S2 MobileNetV4-conv-medium (7.4M, small decoder),
  L0 MobileNetV4-conv-medium + wide decoder (7.5M), L1 MobileNetV4-conv-large + wide decoder (30.5M).
* The encoder choice is a config string; `python -m nepmatte.bench --encoders <timm names>` benchmarks alternatives.

## Training recipe
* **Data on the GPU**: stores are raw uint8 RGBA memmaps; the CPU only gathers bytes. Compositing, true-foreground estimation
  (Blur-Fusion), affine, colour, defocus, noise, distractors, vignette all run on the GPU in a few ms per batch.
* **Loss**: boundary-weighted multi-scale L1 (1/1, 1/2, 1/4) + Laplacian pyramid + Sobel gradient + composition loss on a
  second (true-fg, true-bg) pair + trimap CE + coarse BCE at 1/8; KD adds L1+Lap+grad vs. the teacher alpha.
* **Time-budgeted schedule**: warm-up then cosine to 2% as a function of wall-clock fraction; the last `hi_frac` of the budget
  switches to the 768x576 store with a smaller batch. EMA(0.9995) weights are evaluated and exported.
* **Phases** (scripts/run_session.py): P1 independent training of L1/S0/S1/S2 concurrently on one GPU; P2 restart with lower LR,
  S*/L0 distilled from the P1 L1 EMA, L1 continues with hi-res.
* **Eval**: held-out *groups* (no session leakage): composites on held-out backgrounds, untouched photos, OOD real photos;
  MAD/MSE/SAD/Grad/unknown-band MAD/edge MAD/IoU.

## Inference (`nepmatte/infer.py`, mirrored in JS/Kotlin)
letterbox with edge replication -> network -> crop -> bicubic to source -> guided-filter snap (desktop) -> Blur-Fusion
foreground -> composite on flat ID colour (white/blue/red...), optional 3:4 ID framing.

## Ablations to run (first-class, cheap with this harness)
1. no distractors / no camouflage / no real-mode; 2. no Blur-Fusion fg (composite original pixels); 3. KD vs no KD;
4. full-res head depthwise vs dense; 5. encoder swap (MNv4-small vs MNv3-large vs EfficientNet-lite); 6. int8 vs fp16 vs fp32;
7. train res 384x288 vs 512x384 for S-family latency/quality. Use `--p-distract 0` etc. via train.py flags / AugConfig.
