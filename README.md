## 1. Overview: what was done

- **FC-R10** is the general change detector of the thesis.
  - It never sees an image from any dataset it is evaluated on.
  - Every "after" image it learns from is synthetic.
- **Two models, one merge**
  - **g** marks any change. **s** marks building change.
  - Both are diffusion models on a DINOv3 encoder. A pixel is changed if either one says so.
- **What is new:** g also trains on **R10**, which uses real 10 m Sentinel-2 crops as before images and after images we edit synthetically.
  - On OSCD (Sentinel-2, 10 m), g alone goes from **4.2 to 34.0 F1**.
- **Where it stands:** mean F1 on MaSoN's five datasets is **52.4 vs MaSoN 50.6**, without training on any of them. MaSoN trains one model per dataset.
  - On OSCD alone FC-R10 is still below MaSoN with the standard rule: **36.1 vs 43.5**.
  - With the 10 m operating point it reaches **49.8**. This number is secondary (see §5).

![g and s run on the same input pair; a pixel is changed if g ≥ 0.5 or s ≥ 0.002](img/fig1_prediction_merge.png)

---

## 2. How FC-R10 works

### 2.1 Who sees which data

The rule from the mentors: a general model never sees an image from an evaluation dataset.
One rule changed on **21 Nov**: a *before* image may be a real photo, as in Changen2, as long as every *after* image is made by us and the label is the exact mask of our edit.

![Train, tune and report zones](img/fig2_data_zones.png)

| Zone | What | Details |
|---|---|---|
| **1 · Train** | Synthetic after images | g: Changen2-S9, S10, D10, R10 (52,136 samples) · s: SyntheWorld (16,000 crops) · labels come free with each synthetic edit · R10 drops every location within 50 km of an OSCD city |
| **2 · Tune** | One number, t<sub>s</sub> | DP4 = validation splits of SECOND, JL1-CD, SpaceNet7, CNAM-CD · 11 values tried, best mean F1 kept → **0.002** · never trained on, never reported · OSCD is never used to choose anything |
| **3 · Report** | Evaluated once per seed | Article five (MaSoN Table I): OSCD, LEVIR-CD, SYSU-CD, CLCD, GVLM · Held-out four: OSCD, S2Looking, EGY-BCD, DSIFN · decision rules written down before results exist |

### 2.2 Training data

| Source | Model | Size | What it is |
|---|---|---|---|
| Changen2-S9 | g | 28,136 crops | Generated pairs: real OEM before image, generated after image, 9 land-cover classes. Any class change counts. About 0.5 m. |
| S10 | g | 8,000 tiles | Procedural 10 m tiles (fields, roads, built-up blocks drawn from colour statistics), then the same sensor model as R10. |
| D10 | g | 8,000 pairs | Changen2 pairs degraded to 10 m (area-downsampled, blurred and noised like Sentinel-2). Same synthetic change, coarser look. |
| **R10 (new)** | g | 8,000 tiles | Real Sentinel-2 crop (SSL4EO-S12) as before image, synthetic edit of it as after image. |
| SyntheWorld | s | 16,000 crops | Rendered city scenes. Only new or removed buildings count. Unchanged since FC. |

S10, D10 and R10 teach g what change looks like at Sentinel-2's 10 m, where a building is only a few pixels.

![One before / after / label example per training source](img/fig3_training_data.png)

### 2.3 How one R10 tile is made

1. **Before image.** A real 96 × 96 px crop (960 m across, OSCD's tile size) of a Sentinel-2 RGB scene from SSL4EO-S12, at either of its two dates.
   - 2,972 locations are used.
   - 20 locations are dropped because they lie within 50 km of an OSCD city (Bordeaux, Brasília, Cupertino, Dubai, Las Vegas, Montpellier, Nantes, Paris, Saclay).
2. **Labelled edits.** These are painted onto a copy of the before image, preferably next to existing built-up pixels, and cover 0.5–12 % of the tile.
   - Kinds of edit: new built-up area with real urban texture from 795 windows of other locations (built_real), new built-up area in Changen2 bank colours mapped to Sentinel-2 statistics (built_bank), land clearing, new roads, and demolition.
   - 10 % of tiles get no change.
3. **Unlabelled nuisances** (these should not count as change): season and illumination, a vegetation phenology field, crop-parcel recolouring on vegetated tiles, and water colour.
4. **Sensor on both dates.** Each date gets its own gain, offset, gamma, haze, sub-pixel shift, blur, noise and stretch.
   - Any edit too faint to see (mean difference below 10 grey levels) is dropped.
5. **Stored at 256 px**, the same way OSCD is fed to the model.
   - On average 6.3 % of pixels are changed over the 8,000 tiles (OSCD: 5.2 %).

### 2.4 One prediction, and the merge

- g and s share one architecture: a **DINOv3 ViT-L/16** encoder with satellite weights, fine-tuned at a low learning rate, plus a decoder that runs the diffusion.
- They differ only in training data.
- **Merge rule:**

  `changed ⇔ g ≥ 0.5  or  s ≥ t_s    (t_s = 0.002, chosen on DP4)`

- Why s gets its own low cut-off: s learned buildings only from rendered scenes. On real photos it still ranks pixels well, but its values stay tiny.
- For FC-R10, t<sub>s</sub> was re-chosen on DP4 and again came out at 0.002 (DP4 mean 44.81).

---

## 3. How the diffusion works (transparency diffusion)

**Core idea:** g treats a change as a transparent layer lying on top of the scene.

- It starts from the after image and removes that layer in **20 small steps**.
- At each step it marks where the layer still is.
- The **average of the 20 marks** is the change map.

![Reverse trace of FC-R10's g on R10 tile r10_00047: image being edited, mask per step, final score and decision](img/fig6_reverse_trace.png)

### 3.1 Forward process (building training states)

- Training data comes with a change mask **m**.
- From it the forward process builds states between the after image **B** and a "normal" image, in which every changed pixel shows the before image **A** instead.
- β<sub>t</sub> = t / 20 is the share of the change layer that is still visible.

  `x_t = (1 − m)·B + m·[ β_t·B + (1 − β_t)·A ]`

- At t = 20 the state is the after image. At t = 0 the change is gone.
- Outside the mask nothing ever moves. Real but irrelevant differences (light, season, a slight shift) are never something the process removes.

![Forward states of the R10 training tile from x_20 (after image) to x_0 (normal image)](img/fig4_forward_process.png)

### 3.2 One step inside the network

![Network pipeline for one reverse step, with the 20-step loop](img/fig5_network_step.png)

| Stage | Details |
|---|---|
| Inputs | A, x<sub>t</sub>, B as RGB 256 × 256, and t |
| Encoder | DINOv3 ViT-L/16, SAT-493M satellite weights, fine-tuned. Tokens are taken after blocks 6, 12, 18 and 24. |
| Feature pyramid | 4 levels, from 64 × 64 to 8 × 8, with 128 to 1024 channels |
| TripleFusion + t | 1 × 1 conv on [A, x<sub>t</sub>, B] per level that starts as A − x<sub>t</sub>, plus a timestep embedding |
| UPerNet decoder | 7 output channels at 256 × 256 |
| Outputs | mask m̂ (1), appearance â (3), normal n̂ (3) |

- **Update:** `x_{t−1} = x_t + (β_t − β_{t−1})·m̂·(n̂ − â) = x_t + m̂·(n̂ − â) / 20`
  - â is the model's copy of the after image. n̂ is its guess of the scene without the change.
  - Each step moves the marked pixels 1/20 of the way from â to n̂. The new state goes back in 20 times.
- A and B pass through the encoder once per tile. Only the state is re-encoded each step, so one tile costs **22 encoder passes**.
- Model size: **347 M parameters**, of which 303 M are in the encoder and 44 M in the new layers.

### 3.3 From 20 masks to one answer

- A pixel's change score is the **mean of its 20 step masks**. The pixel is changed if the score is **≥ 0.5**.
- g's answer is then combined with s as in §2.4.
- The original TransFusion also mixes in a reconstruction difference and smooths the result. Here the score is the mask alone, unsmoothed.

Example tiles (g alone, one tile each, so the numbers are noisy):

| Tile | True change | F1, mean of 20 | F1, first step only | Same pixel decision |
|---|---|---|---|---|
| SYSU-CD 01084 (aerial, 0.5 m) | 38.2 % | 70.0 | 71.9 | 98.5 % |
| LEVIR-CD 09743 (aerial, 0.5 m) | 18.1 % | 80.7 | 76.8 | 95.7 % |
| OSCD 00106 (Sentinel-2, 10 m) | 9.2 % | 22.6 | 22.5 | 99.2 % |
| R10 r10_00047 (trained on) | 12.8 % | 83.2 | 84.1 | 99.0 % |

![LEVIR-CD 09743 and OSCD 00106: inputs, truth, score and decision at 0.5](img/fig7_score_examples.png)

### 3.4 How it is trained

- **Data:** 52,136 tiles, all with synthetic after images (Changen2-S9 28,136; S10, D10 and R10 8,000 each).
- **One training sample:**
  - Draw t uniformly from 1 to 20.
  - Half the time build x<sub>t</sub> from the true mask. The other half, build it from the model's own first-step guess (self-conditioning), so that training states look like test-time states.
  - Run one trained forward pass at that t, plus a no-gradient pass for the self-conditioned guess. Compute four losses and take one optimiser step.
  - There is **no 20-step loop during training**.
- **Augmentation:**
  - Irrelevant differences, label unchanged: A/B swap, colour and gamma jitter, colour transfer, blur, noise, misregistration up to 1° and 3 px.
  - No-change pairs with an empty label: 10 % mosaics of unchanged crops, and 10 % an image against an augmented copy of itself.
  - Flips and rotations.

| Loss | On | Target | Value, last epoch |
|---|---|---|---|
| Dice + BCE (weight 1) | mask m̂ | true mask m | 0.169 + 0.106 |
| SSIM + L1 | normal n̂ | (1 − m)·B + m·A | 0.193 |
| MSE | appearance â | B | 0.0019 |
| MSE (consistency) | one reverse step from x<sub>t</sub> | x<sub>t</sub> + m·(A − B) / 20 | ≈ 0.000006 |

- **Optimisation:**
  - AdamW with weight decay 1e-4.
  - Learning rates: 1e-4 for the new layers and 1e-5 for the top ViT block, with each lower block at 0.9× the one above. Cosine schedule.
  - Batch 32, mixed precision with gradient checkpointing.
- **Run:** 9 epochs of about 62 min each on one V100S.
  - The last epoch is kept, so no checkpoint is chosen with labels.
- The consistency loss is nearly zero from the start because one step is a small move.

### 3.5 Where it comes from

- **TransFusion** (Fučka, Zavrtanik and Skočaj, ECCV 2024) detects anomalies. It treats an anomaly as a transparent layer over a normal image and removes it step by step.
- Change detection fits the same picture: the change is the layer, and the before image tells the model what "normal" is.
- What changed for change detection:
  - The model sees A and B as well as the state, fused per level (TripleFusion).
  - Encoder: DINOv3 ViT-L/16 with satellite weights, low learning rate with layer decay.
  - Previous-mask feedback is off (zero input), chosen in the September conditioning tests.
  - Score = mean of the masks only, with no reconstruction term and no smoothing.
  - Training uses self-conditioned states, BCE added to Dice, and irrelevant-difference and no-change augmentation.
  - It is trained on synthetic changes only, never on an evaluation dataset.

---

## 4. How the two connect

- The diffusion described in §3 *is* the mechanism of FC-R10's change model **g**. The trace on the diffusion page is FC-R10's g, seed 42.
- g and s share the same architecture and differ only in training data (§2.4).

### Does the diffusion part matter?

**Verdict from the diffusion page:**

- The 20 steps barely change the answer.
- Training with the diffusion objective does help on unseen data. It helps through precision at the operating point, not through better ranking.

The ablation was done on **FC-S10** (the model before FC-R10), with 3 seeds:

| Comparison | Article five | Held-out four | What it shows |
|---|---|---|---|
| Mean of 20 masks vs first step only (same checkpoints) | 48.99 vs 48.76 | 35.10 vs 35.00 | The steps add nothing measurable. Pixel decisions agree on ≥ 95.8 %. |
| Diffusion-trained vs direct twin (same data and encoder, one pass) | 48.99 vs 48.98 | 35.10 vs 32.11 | +3.0 F1 on the held-out four from the diffusion objective |
| Same pair, threshold-free AP | 48.80 vs 52.66 | 33.69 vs 38.74 | The direct twin ranks pixels better. Diffusion wins by being more precise at the shared threshold. |

- A fourth test, with conditioning closer to the original TransFusion, made the steps slightly worse and was rejected.
- **Proposed thesis wording:** "a transparency-diffusion training objective that regularises a one-shot change predictor; the reverse process is kept because it is the trained model's native inference."

---

## 5. The OSCD problem and how it was fixed

- OSCD is Sentinel-2 at 10 m. Its 96 px tiles are upsampled to 256 for the model, so one ViT patch covers about 60 m.
- Every earlier FC version scored about **19 F1** there, against MaSoN's 43.5.

1. **Diagnosis: g is under-confident, not blind.**
   - At 0.5, FC-D10's g marks only 0.34 % of pixels, while 5.18 % are really changed.
   - Its ranking is decent: AP 28.1, where chance is 5.2.
   - The best possible threshold would give 36.7 F1 at 0.010. That uses OSCD labels, so it is only a ceiling and nothing was chosen with it.
   - Larger inputs (384, 512 px) made it worse.
2. **Fix A: a 10 m operating point.**
   - Inputs at 10 m ground resolution get their own thresholds, chosen on R10-val (1,000 new R10 tiles that were never trained on).
   - Each seed picks its own pair (t<sub>g</sub> = 0.02–0.05).
   - OSCD goes from 20.4 to 33.7 ± 3.1. Other datasets are not 10 m and keep their thresholds.
3. **Fix B: train g on R10.**
   - g becomes confident at the normal cut. On OSCD, g alone reaches 34.0 F1 at 0.5 and its AP rises to 50.3.
   - No special threshold is needed.
4. **Fix A on top of Fix B (secondary).**
   - For FC-R10 the procedure picks g ≥ 0.2 and s ≥ 0.5 on R10-val for all three seeds (76.4 → 83.7 there).
   - On OSCD this gives 36.1 → **49.8 ± 2.4**, above MaSoN's 43.5. Almost all of the gain comes from g; s ≥ 0.5 practically switches the building model off at 10 m.
   - It is *secondary* because R10-val comes from the same generator FC-R10 trains on.

| g on all OSCD test pixels (seed 42) | FC-D10 | FC-R10 |
|---|---|---|
| F1 at 0.5 | 4.2 | **34.0** |
| Pixels marked at 0.5 (true: 5.18 %) | 0.34 % | 1.81 % |
| AP (ranking quality) | 28.1 | **50.3** |
| Ceiling, best threshold (diagnostic only) | 36.7 @ 0.010 | 52.2 @ 0.065 |

![Share of OSCD pixels marked by g at 0.5 vs truly changed](img/fig9_g_calibration.png)

![OSCD F1 by model version](img/fig10_oscd_versions.png)

![OSCD tiles 00001 and 00180: FC-D10 vs FC-R10](img/fig8_oscd_fix.png)

- On the example OSCD tiles, the old g rarely goes above 0.15, so the 0.5 cut marks almost nothing. The new g reaches 0.86–1.0 on the same tiles.
- Tile **00186 stays hard** for every version.

---

## 6. Results

![Article five and held-out four mean F1](img/fig11_benchmarks.png)

| Model (3 seeds) | OSCD | LEVIR-CD | SYSU-CD | CLCD | GVLM | S2Looking | EGY-BCD | DSIFN | **Article five** | **Held-out four** |
|---|---|---|---|---|---|---|---|---|---|---|
| FC | 19.1 | 44.5 | 56.7 | 51.3 | 70.0 | 20.2 | 51.2 | 52.2 | 48.31 | 35.69 |
| FC-D10 | 20.4 ±0.8 | 44.6 ±0.6 | 58.2 ±1.2 | 51.9 ±1.3 | 72.1 ±0.3 | 18.0 ±0.4 | 50.0 ±1.7 | 52.5 ±0.7 | 49.46 | 35.24 |
| FC-D10 + 10 m point | 33.7 ±3.1 | 44.6 ±0.6 | 58.2 ±1.2 | 51.9 ±1.3 | 72.1 ±0.3 | 18.0 ±0.4 | 50.0 ±1.7 | 52.5 ±0.7 | 52.11 | 38.55 |
| **FC-R10** | **36.1 ±0.9** | 44.0 ±1.3 | 58.7 ±0.6 | 51.7 ±1.3 | 71.7 ±1.0 | 17.0 ±0.8 | 48.9 ±1.4 | 52.8 ±0.7 | **52.44** | **38.70** |
| FC-R10 + 10 m point (secondary) | 49.8 ±2.4 | 44.0 ±1.3 | 58.7 ±0.6 | 51.7 ±1.3 | 71.7 ±1.0 | 17.0 ±0.8 | 48.9 ±1.4 | 52.8 ±0.7 | 55.19 | 42.14 |
| MaSoN, Table I (one model per dataset) | 43.5 | 38.9 | 60.6 | 54.3 | 55.4 | – | – | – | 50.6 | – |

- **Pre-registered check passed.**
  - DP4 mean was 44.81 against a bar of 42.86 (FC-D10's 43.86 − 1).
  - Seeds 43 and 44 confirm it (mean5 52.92 / 51.93 / 52.47), so **FC-R10 replaces FC-D10**.
- **Almost the whole gain over FC-D10 is OSCD (+15.7).**
  - Every other dataset moves by at most about 1 point (EGY-BCD −1.1, S2Looking −0.9, SYSU +0.4).
  - So R10 data fixes the 10 m case without hurting the rest.
  - The held-out mean (38.70) is about equal to FC-D10 with the 10 m point (38.55).
- **The 10 m row only changes OSCD.** It is reported next to the main FC-R10 row, never instead of it. All three seeds choose the same thresholds.
- **MaSoN** is not reported on the held-out four because that needs target training. S2Looking, EGY-BCD and DSIFN are not in the MaSoN paper.

---

## 7. Key points

- **R10 uses real before images.** The after image and the label are always ours.
  - This follows Changen2, whose before images are also real photos.
  - No OSCD image is used, and neither is any Sentinel-2 scene within 50 km of an OSCD city.
- **The 10 m operating point was designed after the ceiling diagnostic.** That diagnostic used OSCD labels.
  - The thresholds themselves come only from synthetic R10-val.
  - FC-R10 reaches 36.1 on OSCD without the operating point.
  - 49.8 is reported as secondary because R10-val is in-distribution for FC-R10.
- **MaSoN still wins on OSCD alone** (43.5), but it trains on OSCD's own images. FC-R10 has never seen them.
- **Diffusion is the method, but data does most of the work.** Each gain came from training data, the merge, or calibration (see §4 for the precise ablation).

---