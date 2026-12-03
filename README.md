# dithering-algorithms
Testing some algorithms for dithering

From Wikipedia:
> Dither or dithering is an intentionally applied form of noise used to randomize quantization error, preventing large-scale patterns such as color banding in images. Dither is routinely used in processing of both digital audio and video data, and is often one of the last stages of mastering audio to a CD.  
> A common use of dither is converting a grayscale image to black and white, so that the density of black dots in the new image approximates the average gray level in the original.

I implemented the "classic" error-diffusion algorithms (i.e. Floyd-Steinberg, Atkinson, Sierra, etc.), Bayer-matrices and noise-dithering algorithms.

All of them are parallelized with numba, making the first function call quite long, but then we process images of dimensions 1000x1000px in less than 50ms. This is not real time, but pretty close.

## Quickstart

Use Python 3.2 or newer. Tested on Ubuntu 26.04 LTS with Python 3.12.

If using *uv*:
```sh
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```
Otherwise:
```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Now, simply run
```sh
python3 main.py [input_file_name] [output_folder_name] [-bw for black and white] [-n LEVELS number of grayscale levels]
```

## Results

Using the image "input/david.jpg" outputed in B&W (Of course, we can run it in RGB or grayscale, but it is way less interesting to look at):
![](input/david.jpg)

### Error-Diffusion


| Algorithm | Output |
|---|---|
| Floyd-Steinberg | ![](output/error_diffusion__floyd_steinberg__serpentine-False.png) |
| Atkinson | ![](output/error_diffusion__atkinson__serpentine-False.png) |
| Sierra | ![](output/error_diffusion__sierra__serpentine-False.png) |

### Bayer

| Algorithm | Output |
| --- | --- |
| Bayer 2x2 | ![](output/ordering__bayer_2__strength-0.4.png) |
| Bayer 4x4 | ![](output/ordering__bayer_4__strength-0.4.png) |
| Bayer 8x8 | ![](output/ordering__bayer_8__strength-0.4.png) |
| Bayer 16x16 | ![](output/ordering__bayer_16__strength-0.4.png) |
| Dots | ![](output/ordering__clustered_dot_4__strength-0.4.png) |
| Void and clusters | ![](output/ordering__void_and_cluster__strength-0.4.png) |


### Noise

| Noise distribution | Output |
| --- | --- |
| Blue | ![](output/noise__blue__strength-0.5.png)  |
| Pink | ![](output/noise__pink_noise__strength-0.5.png)  |
| Red | ![](output/noise__red_noise__strength-0.5.png)  |
| Violet | ![](output/noise__violet_noise__strength-0.5.png)  |
| White | ![](output/noise__white__strength-0.5.png) |
| Custom | ![](output/noise__interleaved-gradients__.png)  |








# Have fun on your coding journey

<a href="https://www.buymeacoffee.com/marchartley" target="_blank"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee" style="height: 60px !important;width: 217px !important;" ></a>