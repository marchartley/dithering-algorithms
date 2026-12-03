import numpy as np
from numba import njit, prange

@njit
def dither_with_error_propagation(
	data, num_levels, kernel, serpentine=False
):
	height, width, channels = data.shape
	kh, kw = kernel.shape

	if kh % 2 == 0 or kw % 2 == 0:
		raise ValueError("Kernel dimensions must be odd")

	if num_levels < 2:
		raise ValueError("At least two levels are required")

	cy, cx = kh // 2, kw // 2
	levels = num_levels - 1

	# Extract nonzero kernel coefficients and their offsets.
	# This operation is performed only once per image.
	count = np.count_nonzero(kernel)

	offsets_y = np.empty(count, dtype=np.int64)
	offsets_x = np.empty(count, dtype=np.int64)
	weights = np.empty(count, dtype=np.float64)

	k = 0

	for j in range(kh):
		for i in range(kw):
			weight = kernel[j, i]

			if weight == 0:
				continue

			dy = j - cy
			dx = i - cx

			# Error must only propagate to unprocessed pixels.
			if dy < 0 or (dy == 0 and dx <= 0):
				raise ValueError("Invalid kernel coefficient position")

			offsets_y[k] = dy
			offsets_x[k] = dx
			weights[k] = weight

			k += 1

	# Process the entire image.
	for y in range(height):

		direction = 1

		if serpentine and y % 2 == 1:
			direction = -1

		for i in range(width):
			x = i if direction == 1 else width - 1 - i

			for c in range(channels):
				old = data[y, x, c]

				new = np.round(old * levels) / levels
				new = min(1.0, max(0.0, new))

				data[y, x, c] = new
				error = old - new

				# Distribute the error using the kernel.
				for k in range(count):
					ny = y + offsets_y[k]
					nx = x + offsets_x[k] * direction

					if 0 <= ny < height and 0 <= nx < width:
						data[ny, nx, c] += error * weights[k]

	return data

@njit(inline="always")
def quantize_threshold(value, levels, threshold):
	value = min(1.0, max(0.0, value))
	scaled = value * levels

	base = np.floor(scaled)
	fraction = scaled - base

	if fraction > threshold:
		base += 1

	return base / levels


@njit(parallel=True)
def dither_with_ordering(data, num_levels, matrix, strength=1.0):
	height, width, channels = data.shape
	mh, mw = matrix.shape

	if num_levels < 2:
		raise ValueError("At least two levels are required")

	levels = num_levels - 1

	for y in prange(height):
		for x in range(width):
			threshold = matrix[y % mh, x % mw]

			threshold = 0.5 + strength * (threshold - 0.5)

			for c in range(channels):
				data[y, x, c] = quantize_threshold(
					data[y, x, c],
					levels,
					threshold
				)

	return data


def dither_noise(data, num_levels, noise, strength=1.0):
	return dither_with_ordering(
		data,
		num_levels,
		noise,
		strength
	)



@njit
def dither_dot_diffusion(
	data,
	num_levels: int,
	class_matrix,
	kernel
):
	height, width, channels = data.shape
	mh, mw = class_matrix.shape
	kh, kw = kernel.shape

	if num_levels < 2:
		raise ValueError("At least two levels are required")

	if kh % 2 == 0 or kw % 2 == 0:
		raise ValueError("Kernel dimensions must be odd")

	cy, cx = kh // 2, kw // 2
	levels = num_levels - 1

	n_classes = mh * mw

	# Determine the position of each class in the matrix.
	class_y = np.empty(n_classes, dtype=np.int64)
	class_x = np.empty(n_classes, dtype=np.int64)
	seen = np.zeros(n_classes, dtype=np.bool_)

	for j in range(mh):
		for i in range(mw):
			k = int(class_matrix[j, i])
			if k < 0 or k >= n_classes:
				raise ValueError("Invalid class number")
			# if seen[k]:
				# raise ValueError("Duplicate class number")
			seen[k] = True
			class_y[k] = j
			class_x[k] = i

	# Precompute eligible neighbours for each class.
	max_neighbors = kh * kw

	offsets_y = np.zeros(
		(n_classes, max_neighbors), dtype=np.int64
	)

	offsets_x = np.zeros(
		(n_classes, max_neighbors), dtype=np.int64
	)

	weights = np.zeros(
		(n_classes, max_neighbors), dtype=np.float64
	)

	counts = np.zeros(n_classes, dtype=np.int64)

	for k in range(n_classes):
		j = class_y[k]
		i = class_x[k]

		for ky in range(kh):
			for kx in range(kw):
				weight = kernel[ky, kx]

				if weight <= 0:
					continue

				dy = ky - cy
				dx = kx - cx

				neighbor_class = class_matrix[
					(j + dy) % mh,
					(i + dx) % mw
				]

				if neighbor_class <= k:
					continue

				n = counts[k]

				offsets_y[k, n] = dy
				offsets_x[k, n] = dx
				weights[k, n] = weight

				counts[k] += 1

	# Process the image class by class.
	for k in range(n_classes):
		count = counts[k]

		for y in range(class_y[k], height, mh):
			for x in range(class_x[k], width, mw):

				# Calculate total valid diffusion weight.
				total_weight = 0.0

				for n in range(count):
					ny = y + offsets_y[k, n]
					nx = x + offsets_x[k, n]

					if 0 <= ny < height and 0 <= nx < width:
						total_weight += weights[k, n]

				for c in range(channels):
					old = data[y, x, c]

					new = np.round(old * levels) / levels
					new = min(1.0, max(0.0, new))

					data[y, x, c] = new

					error = old - new

					if total_weight == 0:
						continue

					error /= total_weight

					for n in range(count):
						ny = y + offsets_y[k, n]
						nx = x + offsets_x[k, n]

						if 0 <= ny < height and 0 <= nx < width:
							data[ny, nx, c] += (
								error * weights[k, n]
							)

	return data






@njit(inline="always")
def fract(x):
	return x - np.floor(x)


@njit(inline="always")
def interleaved_gradient_noise(x, y):
	return fract(
		52.9829189 * fract(
			0.06711056 * x +
			0.00583715 * y
		)
	)


@njit(parallel=True)
def dither_interleaved_gradient_noise(data, num_levels):
	height, width, channels = data.shape

	if num_levels < 2:
		raise ValueError("At least two levels are required")

	levels = num_levels - 1

	for y in prange(height):
		for x in range(width):
			threshold = interleaved_gradient_noise(x, y)

			for c in range(channels):
				data[y, x, c] = quantize_threshold(
					data[y, x, c],
					levels,
					threshold
				)

	return data
