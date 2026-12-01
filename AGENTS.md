# Multiscale Image Contrast Enhancement (Wavelets-based)

* Rust code compiled to desktop and web (WASM)
* using egui
* DICONDE(DICOM) support as well as 16 bit PNG or TIFF

## Functionality
Small Software exercise to learn Multiscale Transforms Hessian, Wavelets and Pyramids
16 bit image cannot be displayed on 8 bit monitor because of high dynamic range.
The user unable to see fine details in dark and ligt areas, we need a kind of HDR.
The idea is to use Multiscale for contrast enhancement.
 The image shall be decomposed to layers (1024->512->256->128->...).
The High frequencies should be processed with high pass filters (convolution 5x5 or 7x7).
The low frequency components should be processed with lookup tables like S-form.
Then reverce Wavelet transform shall be computed and the image restored back, now contrast must be much better with preserving of fine details.
The filtering shall be not very aggressive to avoid artefacts.
The software shall load one demo image at start and display it in two windows - original and filtered.
The user shall be able to zoom in/zoom out/pane these images, both windows shall be synchonized.
The suer shall be able to load own DICONDE image, this should be filtered and displayed.
The suer shall be able to change Brightness/Contrast and Sharpness. 
Three sliders required on the right side. In ideal case user shall be able to select wavelet.
These three parameters shall be used in filtering to change Filters and LUTS.
The software should have Menu Bar File->Open DICONDE... Exit (Desktop only), and Help->About...

## GUI
```
+-----------------------------------------------------------+
| MenuBar:  File | Help                                     |
+-----------------------------------------------------------+
| ToolBar: Zoom In | Zoom Out | Pane                        |
+-----------------------------------------------------------+
| Method     |               |                |  Method     |
| -------    |               |                |  ---------- |
| Brightness |               |                |  Brightness |
| Contrast   |    Image 1   <|>   Image 2     |  Contrast   |
| Sharpness  |               |                |  Sharpness  |
| ---        |               |                |  ---        |
| Specific   |               |                |  Wavelet    |
+------------+--------------------------------+-------------+
```

Method is selector of four - No Filter (Original), Pyramids, Wavelets, Hessian
Brightness, Contrast and Sharpness are common parameters
Specific is method specific parameters (Pyramis levels or wavelet, etc

## Example:

![image-20261105202530094](assets/image-20261105202530094.png)

## Test Images

In images\ Folder, start with images\DedMoroz.png 

