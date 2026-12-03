import numpy as np

def generate_bayer_matrix(size):
	if size < 1 or size & (size - 1):
		raise ValueError("Size must be a power of two")

	matrix = np.array([[0]], dtype=np.float64)

	while matrix.shape[0] < size:
		matrix = np.block([
		[4 * matrix,         4 * matrix + 2],
			[4 * matrix + 3, 4 * matrix + 1]
		])

	return (matrix + 0.5) / (size * size)




def generate_void_and_cluster(
	shape=(64, 64),
	sigma=1.5,
	seed=42,
	initial_fraction=0.1,
	max_iterations=10000
):
	height, width = shape
	size = height * width

	if size < 4:
		raise ValueError("Mask is too small")

	if sigma <= 0:
		raise ValueError("Sigma must be positive")

	if not 0 < initial_fraction < 0.5:
		raise ValueError("Invalid initial fraction")

	rng = np.random.default_rng(seed)

	# Periodic Gaussian density kernel.
	y = np.arange(height)
	x = np.arange(width)

	y = np.minimum(y, height - y)
	x = np.minimum(x, width - x)

	gaussian = np.exp(
		-(y[:, None]**2 + x[None, :]**2)
		/ (2 * sigma**2)
	)

	gaussian_spectrum = np.fft.rfft2(gaussian)

	def calculate_density(pattern):
		return np.fft.irfft2(
			np.fft.rfft2(pattern) * gaussian_spectrum,
			s=shape
		)

	def shifted_gaussian(index):
		y, x = divmod(index, width)

		return np.roll(
			gaussian,
			shift=(y, x),
			axis=(0, 1)
		)

	def find_cluster(pattern, density):
		return np.argmax(
			np.where(pattern, density, -np.inf)
		)

	def find_void(pattern, density):
		return np.argmin(
			np.where(~pattern, density, np.inf)
		)

	def remove_dot(pattern, density, index):
		pattern.flat[index] = False
		density -= shifted_gaussian(index)

	def insert_dot(pattern, density, index):
		pattern.flat[index] = True
		density += shifted_gaussian(index)

	# Generate the initial binary prototype.
	count = max(1, int(size * initial_fraction))

	prototype = np.zeros(shape, dtype=np.bool_)

	indices = rng.choice(
		size,
		size=count,
		replace=False
	)

	prototype.flat[indices] = True

	density = calculate_density(prototype)

	# Optimize the initial prototype.
	for _ in range(max_iterations):
		cluster = find_cluster(prototype, density)

		remove_dot(prototype, density, cluster)

		void = find_void(prototype, density)

		insert_dot(prototype, density, void)

		if cluster == void:
			break

	ranks = np.empty(shape, dtype=np.int64)

	# Phase 1:
	# Remove dots and assign the lower ranks.
	pattern = prototype.copy()
	density = calculate_density(pattern)

	for rank in range(count - 1, -1, -1):
		index = find_cluster(pattern, density)

		ranks.flat[index] = rank

		remove_dot(pattern, density, index)

	# Phase 2:
	# Insert dots until half the mask is occupied.
	pattern = prototype.copy()
	density = calculate_density(pattern)

	midpoint = (size + 1) // 2

	for rank in range(count, midpoint):
		index = find_void(pattern, density)

		ranks.flat[index] = rank

		insert_dot(pattern, density, index)

	# Phase 3:
	# Optimize the complementary pattern.
	pattern = ~pattern
	density = calculate_density(pattern)

	for rank in range(midpoint, size):
		index = find_cluster(pattern, density)

		ranks.flat[index] = rank

		remove_dot(pattern, density, index)

	return (ranks + 0.5) / size





def normalize_noise_ranks(noise):
	flat = noise.ravel()
	order = np.argsort(flat)

	ranks = np.empty(flat.size, dtype=np.float64)
	ranks[order] = np.arange(flat.size)

	return ((ranks + 0.5) / flat.size).reshape(noise.shape)


def generate_spectral_noise(shape, beta=1.0, seed=None):
	height, width = shape
	rng = np.random.default_rng(seed)

	noise = rng.standard_normal(shape)

	spectrum = np.fft.rfft2(noise)

	fy = np.fft.fftfreq(height)[:, None]
	fx = np.fft.rfftfreq(width)[None, :]

	frequency = np.sqrt(fx**2 + fy**2)

	# Avoid singularities for negative beta.
	frequency[0, 0] = 1.0

	# Power spectral density proportional to f ** beta.
	spectrum *= frequency ** (beta / 2)

	# Remove the DC component.
	spectrum[0, 0] = 0

	noise = np.fft.irfft2(spectrum, s=shape)

	return normalize_noise_ranks(noise)




def generate_bayer_class_matrix(size):
	matrix = generate_bayer_matrix(size)

	return np.floor(matrix * matrix.size).astype(np.int64)

def generate_void_and_cluster_class_matrix(size, seed=42):
	matrix = generate_void_and_cluster(
		(size, size),
		seed=seed
	)

	return np.floor(matrix * matrix.size).astype(np.int64)


