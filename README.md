# QuickSpec SA100

QuickSpec SA100 is a quick-look spectroscopy app for the **Star Analyser** transmission
gratings (SA100 / SA200). It runs on Linux, macOS and Android (tablet), and is written in
Python with [Flet](https://flet.dev).

You load one or more star images, tap three points, and get a wavelength-calibrated 1D
spectrum. You don't need a calibration lamp: the wavelengths come from the grating geometry.

![Image tab: rectified image with the spectrum band (red) and the sky band (blue)](Screenshot_20261220_152957.png)

![Spectrum tab: Vega and Beta Lyrae, corrected by the instrumental response, with line markers and color band](Screenshot_20261220_152912.png)

## Features

- **Image loading**: PNG, JPEG, TIFF and FITS (including `.fits.gz`). You can select several
  images at once. Each one is calibrated, registered on the first with sub-pixel phase
  correlation, and summed.
- **Calibration frames**: master offset, dark and flat are applied to each frame on loading.
  If a master is missing, the app shows a warning in the Logs tab and loads the images without it.
- **Three-point extraction**: you tap the zero order, the spectrum trace and the sky
  background. The app refines the zero order to the star's centroid, rotates the image so
  the trace is horizontal, and subtracts the sky band from the spectrum band.
- **Wavelength calibration** from the grating equation `λ = d · sin(atan(x / f))`, where
  `x` is the distance to the zero order on the sensor. This is exact, not a linear
  approximation.
- **Spectrum plot**: shows up to 8 colored traces, with optional color band, H/He/Na/Mg/Ca
  line markers and normalization. You can zoom with a pinch.
- **Instrumental response**: computed from a reference star (MILES, CALSPEC…) by fitting a
  polynomial to the measured/reference ratio, with Balmer lines and telluric bands masked.
  It is then applied automatically to every extracted spectrum.
- **1D spectra**: opens existing spectra (FITS with `CRVAL1`/`CDELT1`, or two-column
  DAT/TXT/CSV) to overlay them on the plot.
- **Logs tab**: shows the processing details live, with an optional DEBUG level.

## Workflow

1. **Image tab** → *Open images*: pick one or more frames of the same field.
2. *Select points*: tap the **zero order** (the star), then a point on the **spectrum
   trace**, then a point on the **sky background** next to the trace.
3. The app shows the rectified image, with the spectrum band in red and the sky band in blue.
   The spectrum is added to the **Spectrum tab**.
4. Optional, to compute the instrumental response: extract the spectrum of a reference star,
   then click *Compute response* in the Spectrum tab and choose its reference spectrum. The
   response is saved as `master_response.dat` in the masters directory, and the app divides
   every later spectrum by it.

## Parameters

The **Parameters** tab stores its values in `~/.quickspec-sa100/parameters.json`.

| Section | Parameter | Default |
|---|---|---|
| Grating and optics | Star Analyser (lines/mm) | 200 |
| | Focal length (mm) | 50 |
| | Native sensor pixel size (µm) | 6.54 |
| Wavelength window | λ min / λ max (Å) | 3500 / 7500 |
| Spectrum extraction | Zero-order refinement radius (px, 0 = disabled) | 8 |
| | Spectrum band / sky band thickness (px) | 10 / 20 |
| Corrections offset / dark / flat | Masters directory (empty = image folder) | — |
| | Master offset / dark / flat names | `master_offset`, `master_dark`, `master_flat` |
| Instrumental response | Response name (empty = disabled) | `master_response` |
| | Polynomial degree / instrument resolution (px) / Balmer mask half-width (Å) | 6 / 3.0 / 60 |
| Spectrum display | Line width / Matplotlib line style | 1 / `-` |

Color JPEG/TIFF images are summed in 2×2 blocks when they are read. The app takes this
binning into account automatically in the wavelength calibration.

### Master frames

Masters are looked up by name, in this order of preference: `.fits`/`.fit`/`.fts`, then
`.png`, then `.jpg`/`.jpeg`. The dark must already be offset-subtracted, and the flat must
already be offset- and dark-subtracted.

## Running on Linux / macOS

From the project folder, in a Python environment:

```bash
python3 -m venv .venv-flet
source .venv-flet/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-flet.txt
flet run --module flet_app
```

## Tests

```bash
python -m unittest -v
```

## Building the Android APK

```bash
flet build apk --arch arm64-v8a
```

The APK is created in `build/apk/`. It bundles Python 3.14, NumPy, SciPy, Matplotlib and
Pillow. Matplotlib is extracted to the app's private storage so its fonts are reachable on
Android. The launcher icon is `assets/icon.png`.

## Project layout

| File | Role |
|---|---|
| `flet_app.py` | Flet user interface (Image, Spectrum, Parameters, Logs tabs) |
| `image_io.py` | Raster and FITS image readers |
| `image_processing.py` | Calibration, registration and stacking of frames |
| `calibration.py` | Master frame lookup and loading |
| `spectra_processing.py` | Star Analyser geometry, extraction and wavelength calibration |
| `response.py` | Instrumental response computation, storage and application |
| `spectrum_io.py` | 1D spectrum reading and writing (FITS, DAT/TXT/CSV) |
| `plotting.py` | Matplotlib rendering of spectra and PNG image previews |
| `settings.py` | User parameters and their persistence |
| `test_*.py` | Unit tests |
