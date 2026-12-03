import argparse
import os
import time
from pathlib import Path

import PIL
from PIL import Image

import functools

from kernels import *
from dithering_algorithms import *


def apply_all_error_diffusion_methods(initial_data: np.ndarray, num_levels: int = 2, serpentine: bool = False):
	for method in DIFFUSION_KERNELS:
		data = np.array(initial_data)
		kernel = DIFFUSION_KERNELS[method]
		start_time = time.perf_counter()
		dither_with_error_propagation(data, num_levels, kernel, serpentine)
		end_time = time.perf_counter()
		yield {"name": method, "output": data, "parameters": {"serpentine": serpentine}, "time": (end_time - start_time)}

def apply_all_ordering_methods(initial_data: np.ndarray, num_levels: int = 2, strength: float = 1.0):
	for method in ORDERED_KERNELS:
		data = np.array(initial_data)
		kernel = ORDERED_KERNELS[method]
		start_time = time.perf_counter()
		dither_with_ordering(data, num_levels, kernel, strength)
		end_time = time.perf_counter()
		yield {"name": method, "output": data, "parameters": {"strength": strength}, "time": (end_time - start_time)}

# NOISE_KERNELS
def apply_all_noise_methods(initial_data: np.ndarray, num_levels: int = 2, strength: float = 1.0):
	for method in NOISE_KERNELS:
		data = np.array(initial_data)
		kernel = NOISE_KERNELS[method]
		start_time = time.perf_counter()
		dither_noise(data, num_levels, kernel((255, 255)), strength)
		end_time = time.perf_counter()
		yield {"name": method, "output": data, "parameters": {"strength": strength}, "time": (end_time - start_time)}

	data = np.array(initial_data)
	start_time = time.perf_counter()
	dither_interleaved_gradient_noise(data, num_levels)
	end_time = time.perf_counter()
	yield {"name": "interleaved-gradients", "output": data, "parameters": {}, "time": (end_time - start_time)}

def apply_all_dot_methods(initial_data: np.ndarray, num_levels: int = 2):
	for class_matrix_name in CLASS_MATRICES:
		class_kernel = CLASS_MATRICES[class_matrix_name]
		data = np.array(initial_data)
		start_time = time.perf_counter()
		dither_dot_diffusion(data, num_levels, class_kernel, KNUTH_DIFFUSION_KERNEL)
		end_time = time.perf_counter()
		yield {"name": class_matrix_name, "output": data, "parameters": {}, "time": (end_time - start_time)}

def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("input", help="input image")
	parser.add_argument("output_dir", help="output directory")
	parser.add_argument("-n", "--num_levels", default=2, type=int, help="Number of quantization levels")
	parser.add_argument("-s", "--seed", default=time.time(), type=int, help="Random seed")
	parser.add_argument("-bw", "--black-white", action="store_true", help="Save image in black&white (or grayscale)")
	parser.add_argument("--serpentine", default=False, action="store_true", help="Diffuse error in alternating directions")

	args = parser.parse_args()

	img_path = args.input
	output_dir = Path(args.output_dir).resolve()
	os.makedirs(output_dir, exist_ok=True)
	to_grayscale = args.black_white
	num_levels = args.num_levels
	serpentine = args.serpentine
	seed = args.seed

	try:
		img = Image.open(img_path)
	except FileNotFoundError:
		raise FileNotFoundError(f"File not found: {img_path}")
	except PIL.UnidentifiedImageError:
		raise PIL.UnidentifiedImageError(f"Unknown error while opening: {img_path}")

	img = img.convert("RGB")
	data = np.array(img, dtype=np.float64) / 255.0

	if to_grayscale:
		data = np.floor(
			data.mean(axis=2, keepdims=True) * 255
		) / 255.0

	for func, method_family in {
		functools.partial(apply_all_dot_methods) : "dot",
		functools.partial(apply_all_error_diffusion_methods, serpentine=False) : "error_diffusion",
		functools.partial(apply_all_error_diffusion_methods, serpentine=True) : "error_diffusion",
		functools.partial(apply_all_noise_methods, strength=0.5) : "noise",
		functools.partial(apply_all_ordering_methods, strength=0.4) : "ordering",
	}.items():
		for result in func(initial_data=data, num_levels=num_levels):
			output_name = output_dir / f"{method_family}__{result["name"]}__{"__".join([str(param) + "-" + str(value) for param, value in result["parameters"].items()])}.png"
			print(f"{result["time"] * 1000:.0f}ms ({method_family}) {result["name"]} {"-- " + " ".join([str(param) + "=" + str(value) for param, value in result["parameters"].items()]) if result["parameters"] else ""}")
			resulting_image = result["output"]
			if to_grayscale:
				resulting_image = resulting_image[:, :, 0]
			image = Image.fromarray(np.round(resulting_image * 255).astype(np.uint8))
			image.save(output_name)

	return


	for method in DIFFUSION_KERNELS:
		kernel = DIFFUSION_KERNELS[method]
		print(f"{method}: ", end="")
		data = np.array(initial)
		start = time.perf_counter()

		dither_with_error_propagation(
			data,
			num_levels,
			kernel,
			serpentine
		)

		print(f"{time.perf_counter() - start:.4f}s")

		if to_grayscale:
			data = data[:, :, 0]
			# initial = initial[:, :, 0]

		image = Image.fromarray(
			np.round(data * 255).astype(np.uint8)
		)

		image.show()
		image.save(f"{output_dir}error-diffusion__{method}.png")

	for method in ORDERED_KERNELS:
		kernel = ORDERED_KERNELS[method]
		print(f"{method}: ", end="")
		data = np.array(initial)
		start = time.perf_counter()

		dither_with_ordering(
			data,
			num_levels,
			kernel
		)

		print(f"{time.perf_counter() - start:.4f}s")

		if to_grayscale:
			data = data[:, :, 0]
		# initial = initial[:, :, 0]

		image = Image.fromarray(
			np.round(data * 255).astype(np.uint8)
		)

		image.show()
		image.save(f"{output_dir}ordered__{method}.png")

	for method in NOISE_KERNELS:
		kernel = NOISE_KERNELS[method]
		print(f"{method}: ", end="")
		data = np.array(initial)
		start = time.perf_counter()

		dither_with_ordering(
			data,
			num_levels,
			kernel((255, 255), seed=seed)
		)

		print(f"{time.perf_counter() - start:.4f}s")

		if to_grayscale:
			data = data[:, :, 0]
		# initial = initial[:, :, 0]

		image = Image.fromarray(
			np.round(data * 255).astype(np.uint8)
		)

		image.show()
		image.save(f"{output_dir}noise__{method}.png")

	for class_matrix_name in CLASS_MATRICES:
		class_kernel = CLASS_MATRICES[class_matrix_name]
		print(f"{class_matrix_name}: ", end="")
		data = np.array(initial)
		start = time.perf_counter()

		dither_dot_diffusion(
			data,
			num_levels,
			class_kernel,
			KNUTH_DIFFUSION_KERNEL
		)

		print(f"{time.perf_counter() - start:.4f}s")

		if to_grayscale:
			data = data[:, :, 0]

		image = Image.fromarray(
			np.round(data * 255).astype(np.uint8)
		)

		image.show()
		image.save(f"{output_dir}dot__{class_matrix_name}.png")

	print(f"interleaved-gradient: ", end="")
	data = np.array(initial)
	start = time.perf_counter()

	dither_interleaved_gradient_noise(data, num_levels)

	print(f"{time.perf_counter() - start:.4f}s")

	if to_grayscale:
		data = data[:, :, 0]

	image = Image.fromarray(
		np.round(data * 255).astype(np.uint8)
	)

	image.show()
	image.save(f"{output_dir}interleaved-gradient.png")

if __name__ == "__main__":
	main()