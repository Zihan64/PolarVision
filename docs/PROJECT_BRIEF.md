# PolarVision — Technical Documentation

> Full technical reference: physics, algorithm design, code architecture, current state, known issues, and open work.

---

## 1. Project Background

### Basics

| Item | Detail |
|---|---|
| Project name | PolarVision |
| Goal | Detect micro-cracks and residual stress in transparent components (glass) using polarized optical imaging and image processing / ML |
| Deliverable | Windows executable (.exe), usable immediately with a plugged-in USB webcam |
| Stack | Python 3.12 + PyQt5 + OpenCV, packaged with PyInstaller |
| Version | v0.1.0 |

### Positioning

A **hardware + software** inspection prototype:
- **Hardware**: polarizer optical path (polarizer → specimen → analyzer) + USB camera
- **Software**: live capture, polarization enhancement, crack/stress extraction, feature computation, risk grading, report generation

The software is complete and packages into a working exe. The optical hardware has not yet been integrated with the software (see Known Issues).

---

## 2. Physics

### Stress birefringence (photoelasticity)

Transparent materials (glass, acrylic, plastics) are optically isotropic when unstressed. Under **residual stress or crack-tip stress concentration** they become anisotropic and exhibit **birefringence**: incident linearly polarized light splits into fast and slow components, accumulating a phase retardation δ.

Under a **crossed-polarizer configuration** (polarizer and analyzer 90° apart):

- **Unstressed regions** → polarization state unchanged → fully blocked by the analyzer → appear **black**
- **Stressed / cracked regions** → polarization state altered → light partially passes → appear as **bright fringes**
- **Under white light**, δ varies with wavelength → **colored interference fringes** (isochromatics) appear

Higher stress → larger retardation → higher fringe order → progression from grey-white → single color (blue/yellow) → full rainbow.

### The three reference specimens

The team photographed three real glass slides for comparison:

1. **Intact** — nearly transparent and colorless between polarizers
2. **Minor stress** — a single blue interference color (low order)
3. **Pronounced stress point** — multi-colored rainbow fringes (high order), clear stress concentration

---

## 3. Hardware Design

### Target optical path

```
[LED white backlight]
       ↓ illumination
[Polarizer A — polarizer]
       ↓ linearly polarized light
[Transparent specimen — glass sample]
       ↓ stressed regions induce birefringence
[Polarizer B — analyzer, crossed 90° to A]
       ↓ unstressed = black, stressed = colored fringes
[USB camera — HD 1080P WEBCAM]
       ↓
[PC running PolarVision.exe]
```

### Capture mode decision

The project uses **single-angle capture** (fixed crossed polarizer + analyzer) because:
- Lowest hardware barrier — no motorized rotation stage or polarization camera required
- Low cost (two polarizer sheets, a few dollars)

The code retains an interface for **four-angle mode** (I₀/I₄₅/I₉₀/I₁₃₅ + Stokes parameters) in `compute_polar_response_four_angle()`. A future hardware upgrade (motorized analyzer, or a polarization camera such as the Sony IMX250MZR) can enable it directly.

---

## 4. Algorithm Design

### 4.1 Polarization response S in single-angle mode

Single-angle capture lacks the four analyzer angles needed for true Stokes parameters, so S is approximated in HSV space:

```
V      = HSV value channel (0..255)      — how bright the pixel is
Sat    = HSV saturation channel (0..255) — how "colored" the pixel is
Chroma = (Sat × V) / 255²                — true chroma (brightness-weighted)

S = sqrt( (V/255)² + Chroma² ) / sqrt(2)      range [0, 1]
```

**Critical design decision**: saturation **must** be weighted by value. HSV's S channel is unreliable at low V — a near-black pixel like RGB=(0,1,0) can report very high saturation. Using the raw S channel causes camera noise on a dark background to be misread as strong stress signal. This was a key bug found during development.

### 4.2 Full pipeline

```
Input frame (BGR)
  │
  ├─① compute_polar_response_single() → S map (float32, 0..1)
  │
  ├─② Build validity mask from the RAW S: response_mask = (S >= 0.18)
  │     ⚠️ Critical: must use S BEFORE CLAHE. Otherwise CLAHE amplifies
  │        dark-region noise into false edges, and even "intact" samples
  │        come back covered in detected cracks.
  │
  ├─③ enhance_response()
  │     • normalize to uint8
  │     • CLAHE local histogram equalization (clipLimit adjustable, default 3.0)
  │     • Gaussian blur denoise (was bilateral; switched for 5-10x speedup)
  │     → enhanced greyscale map
  │
  ├─④ make_color_visualization() → TURBO false-color mapping
  │     ⚠️ Note: the "rainbow" in the top-right panel is FALSE COLOR,
  │        not the glass's real color — greyscale values mapped to a
  │        rainbow ramp so the human eye can resolve intensity steps.
  │
  ├─⑤ extract_crack_candidates()
  │     • Canny edge detection (adjustable, default 60/150)
  │     • restrict search to response_mask
  │     • morphological closing to bridge broken edges
  │     • connected-component filtering (drop blobs < min_area)
  │     → crack_mask (binary)
  │
  ├─⑥ extract_stress_anomaly()
  │     • high saturation AND some brightness → colored interference fringes
  │     • OR very bright regions
  │     • morphological open/close cleanup
  │     → stress_mask (binary)
  │
  └─⑦ make_overlay() → original + red crack contours + translucent yellow stress regions
```

### 4.3 Feature vector (12-D)

Feature definitions:

```
x = [L, W, A_c, θ, C, N_b, N_t, P_mean, P_max, A_s, G_t, H]
```

| Symbol | Meaning | Computation |
|---|---|---|
| L | Total crack length | pixel count after skeletonization |
| W | Mean width | A_c / L |
| A_c | Crack area | non-zero pixels in crack_mask |
| θ | Principal direction | dominant eigenvector of the image-moment covariance |
| C | Curvature proxy | skeleton length / endpoint Euclidean distance |
| N_b | Branch count | skeleton points with 3×3 neighbor count ≥ 4 |
| N_t | Endpoint count | skeleton points with 3×3 neighbor count = 2 |
| P_mean | Mean polar response | mean of S within crack regions |
| P_max | Max polar response | max of S within crack regions |
| A_s | Stress anomaly area | non-zero pixels in stress_mask |
| G_t | Crack-tip gradient | mean Sobel gradient magnitude at skeleton endpoints |
| H | Texture entropy | Shannon entropy of the greyscale histogram (64 bins) |

**Skeletonization**: prefers `cv2.ximgproc.thinning()` (C++ Zhang-Suen), 3-5× faster than `skimage.skeletonize`; falls back to an iterative morphological approximation when unavailable.

### 4.4 Risk score and grading

```
R = w₁·(L/L_max) + w₂·(A_s/A_max) + w₃·(G_t/G_max) + w₄·(P_max/P_ref)

Default weights: w₁=0.30, w₂=0.30, w₃=0.20, w₄=0.20
Default norms:   L_max=6000, A_max=200000, G_max=120, P_ref=1.0
Result clipped to [0, 1]
```

Grade thresholds:

| R range | Label | Meaning | Display color |
|---|---|---|---|
| < 0.15 | INTACT | no significant defects | green |
| 0.15 – 0.35 | MINOR | minor cracking, monitor | yellow |
| 0.35 – 0.65 | MEDIUM | moderate risk, re-inspect | orange |
| > 0.65 | HIGH | high risk, replacement advised | red |

**The normalization constants still need calibration against real specimens** — current values are empirical starting points.

### 4.5 Classifier

- **Current**: pure rule-based (risk score R → threshold grading), since no labeled training data exists
- **Reserved**: RandomForest interface. If `model.joblib` sits next to the exe, the program switches to ML inference automatically
- **Training flow**: capture labeled specimens → export JSON features via the CLI → aggregate into a CSV → call `PolarVisionClassifier.train_from_csv()`

---

## 5. Code Architecture

```
polarvision/
├── main.py                    # entry point, calls gui.main()
├── build.bat                  # Windows build script (pure ASCII + CRLF)
├── build.ps1                  # PowerShell fallback build script
├── run_dev.bat                # dev mode: run Python directly, no packaging
├── build.spec                 # PyInstaller config
├── requirements.txt
├── README.md
├── sample_images/             # demo-mode assets
│   ├── real_intact.png        # real specimen: intact
│   ├── real_minor.png         # real specimen: minor stress (blue)
│   ├── real_high.png          # real specimen: pronounced stress (rainbow)
│   └── intact/minor/medium/high.png   # synthetic test images
└── polarvision/
    ├── __init__.py
    ├── processing.py          # polar response, enhancement, crack/stress extraction
    ├── features.py            # 12-D feature extraction, risk score, grading
    ├── classifier.py          # rule-based + optional RandomForest
    ├── cameras.py             # camera enumeration (Windows DirectShow + brute-force probe)
    ├── welcome.py             # animated splash/welcome screen
    ├── gui.py                 # PyQt5 main window + camera thread + demo-mode thread
    ├── cli.py                 # CLI: run the pipeline on one image, emit a report
    ├── report.py              # PNG composite report + JSON feature file
    └── synthetic.py           # synthetic test image generator
```

### Key modules

**cameras.py** — camera enumeration
- On Windows, prefers DirectShow (via pygrabber) for friendly device names like "HD 1080P WEBCAM"
- Falls back to brute-force probing of cv2 indices 0..8
- Keyword heuristics distinguish external USB (`USB`/`Logitech`/`webcam`) from built-in (`Integrated`/`ThinkPad`)
- **Automatically prefers the external USB camera**

**gui.py** — main window
- Left: 2×2 panels — original / polar-enhanced color / polar-enhanced grey / detection overlay
- Right: camera dropdown + Refresh/Connect buttons, 6 parameter sliders, result panel, report buttons
- `CameraThread`: QThread background capture at 15 fps, force-resized to 640×480
- `DemoThread`: **starts automatically when no camera is present**, cycling real specimen images so the screen is never blank
- Background device rescan every 3 seconds, supports USB hot-plug
- **Frame skipping**: the full pipeline runs every 2nd frame; intermediate frames only refresh the original panel

**welcome.py** — splash screen
- Custom-drawn background: two rotating polarizers (line hatching indicates polarization axis, crossed configuration) plus a central colored stress rosette
- Main title typed out character by character (typewriter effect)
- Blue START button with a breathing glow
- Click triggers a full-screen fade using `windowOpacity` rather than `QGraphicsOpacityEffect` — the latter conflicts with custom paintEvent and produces QPainter warnings
- Footer: "v0.1.0 · Polarized Inspection System"

---

## 6. Performance Tuning Log

Applied to address stutter on low-spec laptops:

| Item | Change | Effect |
|---|---|---|
| Camera frame rate | 30 fps → 15 fps | halves CPU load |
| Capture resolution | 1280×720 → forced 640×480 | ~1/3 the pixels to process |
| Skeletonization | skimage.skeletonize → cv2.ximgproc.thinning | 3-5× faster |
| Denoise filter | bilateralFilter → GaussianBlur | 5-10× faster |
| Pipeline cadence | every frame → every 2nd frame | halves algorithmic load again |
| Splash animation | 30 fps → 15 fps | halves splash-screen CPU |

Measured single-frame pipeline: ~65 ms at 640×480. With frame skipping, effective load is roughly a quarter of the original.

---

## 7. Current State

### Done ✓

- Complete software pipeline (capture → enhance → detect → features → grade → report)
- PyQt5 GUI with animated splash screen
- USB camera auto-enumeration with preference logic, hot-plug support
- Demo-mode fallback when no camera is present
- PyInstaller packaging into a Windows exe, verified running on real hardware
- Live camera integration confirmed (enumerated as "[1] WebCamera (DirectShow)")

### Open / problematic ⚠️

**Core issue: heavy false positives on non-polarized input**

Symptom: pointed at ordinary scenes (curtains, walls, desktops, a glass slide under normal room light), the software almost always reports HIGH, with wildly inflated features (e.g. L=30647, A_c=64442).

Cause: the algorithm assumes input from a **crossed-polarizer optical path**, where the background is largely black and only stressed regions light up. Under ordinary illumination the whole frame is bright, and CLAHE amplifies background texture (desk grain, paper, edge glints) into false edges that all count as cracks.

**Improvements not yet implemented**:
1. Input-validity check — measure the dark-background fraction; if below ~30%, declare the input non-conforming and output N/A rather than a bogus grade
2. Recalibrate `RiskWeights` normalization constants against real crossed-polarizer specimens
3. Collect a labeled dataset and train a real RandomForest classifier
4. Integrate and co-validate the optical hardware with the software

---

## 8. Build and Deployment

### Build flow

```bat
:: Prerequisite: the project must live in a pure-ASCII path, e.g. C:\Projects\polarvision\
:: Non-ASCII path segments break `python -m venv`

Double-click build.bat
  → [0/4] check Python
  → [1/4] create venv
  → [2/4] install dependencies (numpy, opencv, scikit-learn, PyQt5, pygrabber, pyinstaller)
  → [3/4] self-test (generate synthetic images + run the CLI once)
  → [4/4] PyInstaller packaging

Output: dist\PolarVision\PolarVision.exe (~12 MB) + _internal\ folder (~200 MB)
```

### Deployment

Copy the entire `dist\PolarVision\` folder to the target machine — **no Python installation needed**.
`PolarVision.exe` must sit alongside `_internal\`; copying the exe alone causes an immediate crash.

### Pitfalls already hit (important — do not repeat)

| Problem | Cause | Fix |
|---|---|---|
| `'...' is not recognized as an internal or external command` | build.bat contained non-ASCII text, misdecoded by cmd | rewrote build.bat as pure ASCII with CRLF line endings |
| `Failed to create venv` | project path contained non-ASCII characters or spaces | move to `C:\Projects\PolarVision\` |
| `python --version` produces no output at all | Windows' stub "fake Python" (the Store shim in WindowsApps) | install real Python 3.12 from python.org with "Add python.exe to PATH" checked |
| pip reports `Cannot connect to proxy` / `WinError 10061` | system-level proxy (VPN / circumvention tool) intercepting traffic | quit the proxy software, or run `netsh winhttp reset proxy` as administrator |
| Extra nesting plus a `__MACOSX` folder after unzip | archive was created on macOS | descend to the level that actually contains build.bat |

---

## 9. Usage

### Normal operation (camera present)

1. Plug in the USB camera
2. Double-click `PolarVision.exe`
3. Splash animation → click START
4. Main window auto-connects to a camera (external USB preferred)
5. The dropdown on the right switches devices manually; "Refresh" rescans
6. Six sliders tune parameters live: Edge low/high (Canny), Saturation thr, Brightness thr, CLAHE clip, Min crack area
7. "Save Report" → composite PNG report + JSON feature file written to `reports/`
8. "Snapshot" → saves the current raw frame

### Demo mode (no camera)

Launched without a camera, the software cycles the three real specimen images (intact → minor → pronounced stress) and the status bar reads "DEMO MODE". Serves as a presentation fallback and covers camera failures.

### Offline batch processing

```bash
python -m polarvision.cli path/to/image.jpg --out reports/
```

Runs the full pipeline on a single image, emitting a report PNG and feature JSON.

---

## 10. Backlog

In priority order:

1. **[High] Input-validity detection** — determine whether the frame conforms to a crossed-polarizer setup (dark-background fraction) and suppress bogus grades when it does not
2. **[High] Build and integrate the optical path** — polarizer + analyzer + backlight; validate the algorithm under a real crossed-polarizer configuration
3. **[Medium] Parameter calibration** — recalibrate RiskWeights normalization constants on real specimens
4. **[Medium] Data collection and RF training** — capture and label several images per class, train the RandomForest
5. **[Low] Enable four-angle mode** — add a motorized analyzer and replace the HSV approximation with full Stokes parameters
6. **[Low] PDF report export** — currently only PNG + JSON
7. **[Low] History database** — persist past inspections for traceability

---

## 11. Development Notes

- After editing any `.py` file, **build.bat must be re-run** for changes to take effect in the exe
- `build.bat` and `run_dev.bat` **must stay pure ASCII with CRLF**; any Chinese character breaks Windows cmd
- The current false positives stem from **input violating the algorithm's assumptions**, not from a code bug — keep these two distinct when discussing
- The rainbow in the top-right panel is a **false-color mapping**, not real color; it is easily misread
