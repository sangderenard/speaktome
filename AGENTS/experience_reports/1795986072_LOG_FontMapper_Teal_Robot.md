# FM38 teal robot render

On November 29, 2026, the packaged `fontmapper.FM16.FM38` module returned a 960 × 960 color glyph PNG from an HTTP upload. The files for this run are in `C:/dev/Powershell/artifacts/fontmapper-teal-robot/`.

The original archive is in `C:/Users/alber/Documents/AI Projects/FontMapper/FM16/`. Its `serversimple.yaml` supplies the 15 glyphs in training order for the bundled 8-point FM37 checkpoint. That combination produced heavy speckling. The selected render uses the archive's `FM24--12-32-64-1024-0.15-0.01-prev---model.pth_epoch_3.pth` with the full 12-point Consolas character set. Dropout is zero for inference. The server renders separate glyph grids for red, green, and blue. The UTF-8 text companion comes from a separate upload of the same input converted to luminance. The three logged grids matched for that upload.

## Repeat the render

Run these commands in PowerShell 7 on this machine. The Python 3.11 installation on PATH has the working Torch and torchvision pair. The YAML uses absolute paths to the archived checkpoint and font.

```powershell
Set-Location C:/dev/Powershell
$env:PYTHONPATH = 'C:/dev/Powershell/speaktome'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
python -m fontmapper.FM16.FM38 artifacts/fontmapper-teal-robot/robot.yaml server
```

Once FM38 prints `Serving at port 8000`, submit an image from a second PowerShell 7 window. The example writes the response into the current directory. Stop FM38 with Ctrl+C when finished.

```powershell
$photo = Get-Item 'C:/dev/Powershell/artifacts/fontmapper-teal-robot/robot-input-960.png'
$result = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/process_image' -Form @{image_file = $photo}
[IO.File]::WriteAllBytes((Join-Path $PWD 'robot-render.png'), [Convert]::FromBase64String($result.image_data))
```

## Input size comparison

Four independent uploads from the original portrait used the same `robot.yaml`. Inputs of 240, 480, and 720 pixels square yielded grids of 30 × 20, 60 × 40, and 90 × 60 glyphs. The original 1254 × 1254 PNG yielded 157 × 105 glyphs and a 1256 × 1260 output after FM38 padded to whole glyph cells. The individual response PNGs and comparison sheet are in `artifacts/fontmapper-teal-robot/sizes/` in the outer workspace.

## Rotated hue planes at 512 pixels

The original `Documents/AI Projects/FontMapper/FM16/FMS6.py` serves the hue-band interface used by `interface4a.html`. The interface exposes rotation locked to input or output hue. The seven named hues in the server table are 0, 30, 60, 120, 240, 270 and 275 degrees. The saved request selects those seven entries with matching input and output hues. The current interface's default list includes additional colors. A standalone historical seven-band preset was not verified.

Waitress served the archived Flask app at `127.0.0.1:18438/process_image` using the same `robot.yaml` checkpoint, font, dropout, CPU and batch size as the earlier FM38 run. Each request used the original color photograph. FMS6 separated the hues, rotated each plane for glyph selection and derotated the glyph image for composition. The jittered profile uses fixed offsets of at most one pixel per axis.

The controlled comparison is in `artifacts/fontmapper-teal-robot/radial/comparison/clarity-comparison.png`. At 240 pixels FMS6's RGB mode retained the teal shell. With seven aligned hue bands the palette changed, then enabling rotation broke up the previously aligned strokes. At 192 pixels the rotation path also cropped the frame before classification. FMS6 uses 8 × 15 glyph cells here. Its padding calculation subtracts the input dimension modulo 120 from the glyph dimension (FMS6.py lines 1128–1136). For a 192-pixel square this removed 64 pixels across and 57 down. A 240-pixel square gained black padding instead and kept the portrait in frame.

For the 512 × 512 comparison, a centered 512-pixel portrait traveled on a black 608 × 615 canvas, dimensions at which the native padding calculation returns zero. The delivered PNGs retain the portrait rectangle starting at (48, 51). All three used identical input bytes. The denser pass enables horizontal oversampling level 1 on each of the seven rotated bands. One 512-pixel run took 14.6 seconds for the base radial pass and 36.0 seconds with oversampling. The fraction of all output pixels with at least one channel above 32/255 rose from 20.1% to 27.3%. This measures visible mark coverage, not perceptual saturation. The request JSONs and images are in `artifacts/fontmapper-teal-robot/radial/framed-512/`.

On the follow-up “can you run this image through those settings, try 1024x1024”, the supplied 768 × 768 opaque RGBA `novo-typewriter.png` was resized to 1024 × 1024 with Lanczos. The same dense request JSON ran for 108.8 seconds on a 1088 × 1095 guard canvas. The output rectangle began at (32, 35). The verified RGB PNG is in `artifacts/fontmapper-novo-typewriter/novo-typewriter-1024-dense-roygbiv.png`. The patterned background produces dense colored marks throughout, with the eyes and faceplate faintly visible.

The follow-up “try that through rgb aligned please” used the same Novo source, Lanczos enlargement, guard canvas and crop. FMS6 accepted the existing `framed-512/rgb.json` profile and returned a verified 1024 × 1024 RGB PNG after cropping. The local run took 18.4 seconds and the output is `artifacts/fontmapper-novo-typewriter/novo-typewriter-1024-rgb-aligned.png`.

The request “I forgot how limited the reproduction clarity was. can we go to rgb, limited character ramp, aligned, fairly large image to font size ratio” used FMS6's aligned RGB route with the 15-character `serversimple.yaml` ordering, its FM37 modelsimple checkpoint, 8-point Consolas and zero inference dropout. At 1536 × 1536 the 5 × 8 cells give roughly 307 columns and 192 rows. The PNG and the effective YAML are in `artifacts/fontmapper-novo-typewriter/`. The render took 34.1 seconds. The silhouette is visible at reduced scale, with weak contrast across the faceplate and eyes.

### Meowdoku hosting audit

The read-only audit identified the existing loopback command-worker pattern in `turing/examples/meowdoku/deploy/instances.json` and the POST routing and access checks in `turing/examples/meowdoku/server.py`. The proposed public-facing handler would accept one static PNG plus a known profile name, verify dimensions and encoded size before decode, and build the FMS6 form internally. A proposed initial public ceiling is 192 pixels per axis and 256 KiB encoded, with one active conversion shared between instances, a busy response and a worker deadline. Production still needs peak-memory, concurrent game-readiness and worker-recovery tests. The native FMS6 route accepts caller-controlled resize dimensions before its own five-million-pixel check, reloads weights per request and prints glyphs. The hosted worker would need service-readable assets, an isolated ML runtime and quiet request logging. No deployment was performed.

## Prompt history

> can you find the means to run the old image to ascii but also the ascii is rendered in an image, from FM## where ## is probably some number, there were many versions of the fontmapper, we're looking for one that we can run and serve it up an image and get ascii art back, we want to get a teal robot image put it through that and get the output to show someone

> that's the mechanics, as you can see, the method doesn't always click, there's a lot of configuration

> there you go you found a great settings profile/contract/w/e that is great do you wanna make a few images at different sizes of original

> can you do a radial roygbiv render with all the other settings the same, maybe jitter on the alignment

> things crashed. I'm not sure it's best to go back to old versions, i dunno, the one I want you to use has radial offsets for the text plane relative to the image plane that allow the ascii itself to be at radial distributions, and there should be a default roygbiv color profile path

> I am almost certain the most mature version works as a server, and might need to be given a new port

> but work kinda small sizes

> send a subagent to audit hosting the fontmapper server as part of the meowdoku server, with restricted settings and input image size

> wow, investigate why 24 was so much clearer, whether the most mature version lost the plot

> sorry it wasn't the 24, just, why did your robot picture that looked so good in color look so good, let's go up to 512 x 512 and see if we can get that dense ritch saturation of tone and color, with the radial and roygbiv color channels

The source portrait was made with built-in ImageGen using this prompt.

> A studio portrait of a small teal enamel tin robot with two round glowing cream eyes, a dark inset faceplate, and a single antenna. Head and shoulders fill a square frame against a nearly black background. Bold silhouette and broad highlights, legible at thumbnail size. No text.
