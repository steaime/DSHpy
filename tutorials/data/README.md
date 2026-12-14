# Tutorial data

Input files of the tutorials, one folder per dataset. The tutorials run from the `tutorials` folder: they read
`data/<dataset>` and write their results in `output/<tutorial>`, which git ignores.

| Folder | Used by | Content |
|---|---|---|
| `samples` | tutorials 1, 2 | `MIfile.dat`: 2 speckle images, 200x300 pixels, 8 bit (also in `tests/data`, for the test suite); `MIfile16bit.dat`: 16-bit images. Metadata in `metadata.ini`, `metadata16bit.ini` |
| `ROI_test` | tutorials 4, 6 | `MI.raw`: 10 speckle images, 256x256 pixels, 8 bit, 10 images per second (`MI_metadata.ini`); `MI_imgTimes.dat`: image and exposure times; `px_mask.raw`: mask of valid pixels (256x256, 8 bit); `config/ROIprocConfig_manual.ini` and `config/ROI_mask.raw`: hand-written configuration of a DLS analysis, with its ROI mask |
| `SALS_test` | tutorial 5 | `MI_SLS.raw`: 40 SALS images, 8 bit, one sweep of 40 exposure times (`MI_SLS_exptimes.dat`), with pixel mask (`MI_SLS_pxmask.raw`); `MI_DLS.raw`: 50 SALS images, 8 bit, 10 images per second, with image times (`MI_DLS_imgTimes.dat`) and pixel mask (`MI_DLS_pxmask.raw`). See below |
| `DLS` | tutorial 7 | ALV correlator files `DLS_200nm*.ASC`: correlation functions and count rates at 4 angles (30, 60, 90 and 120 degrees, angle IDs 12 to 15), 5 repetitions of 30 s each (`_0001` to `_0005`). `*_averaged.ASC`: averages written by the ALV software, not used by the tutorial; `STANDARD.TOL`: file of the ALV software, not used by the tutorial |

## Reduced SALS images

The original DLS images of tutorial 5 are 1088x2040 pixels (111 MB): too large for the repository. `SALS_test`
keeps 1 pixel out of 3 along both axes (363x680 pixels, 12 MB), and so does the pixel mask. Pixel values are not
modified (no binning), so every pixel kept has its original time series; `px_size = 3` in `MI_DLS_metadata.ini`,
and the tutorial divides pixel coordinates (beam center, ROI radii) by 3. With the ROIs of the tutorial, g2-1
computed on the reduced images differs from the one computed on the original images by 1% to 5% of its initial
value, because each ROI averages fewer pixels.

The original SLS images are 1080x1080 pixels (47 MB), reduced in the same way to 360x360 pixels (5 MB), with
`px_size = 3` in `MI_SLS_metadata.ini`. With the ROIs of the tutorial, the SLS intensities computed on the reduced
images differ from those computed on the original images by 0.2% to 1.2%, with the same exposure times selected.

Full-size data are kept, out of git, in `originals` (ignored by git).
