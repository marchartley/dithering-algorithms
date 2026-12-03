import numpy as np

from kernel_generation_functions import *

#### ERROR-DIFFUSION MATRICES


FLOYD_STEINBERG = np.array([
	[0, 0, 0],
	[0, 0, 7],
	[3, 5, 1]
], dtype=np.float64) / 16


ATKINSON = np.array([
	[0, 0, 0, 0, 0],
	[0, 0, 0, 0, 0],
	[0, 0, 0, 1, 1],
	[0, 1, 1, 1, 0],
	[0, 0, 1, 0, 0]
], dtype=np.float64) / 8


SIERRA = np.array([
	[0, 0, 0, 0, 0],
	[0, 0, 0, 0, 0],
	[0, 0, 0, 5, 3],
	[2, 4, 5, 4, 2],
	[0, 2, 3, 2, 0]
], dtype=np.float64) / 32


SIERRA_TWO_ROWS = np.array([
	[0, 0, 0, 0, 0],
	[0, 0, 0, 4, 3],
	[1, 2, 3, 2, 1]
], dtype=np.float64) / 16


SIERRA_LITE = np.array([
	[0, 0, 0],
	[0, 0, 2],
	[1, 1, 0]
], dtype=np.float64) / 4


JARVIS_JUDICE_NINKE = np.array([
	[0, 0, 0, 0, 0],
	[0, 0, 0, 0, 0],
	[0, 0, 0, 7, 5],
	[3, 5, 7, 5, 3],
	[1, 3, 5, 3, 1]
], dtype=np.float64) / 48


STUCKI = np.array([
	[0, 0, 0, 0, 0],
	[0, 0, 0, 0, 0],
	[0, 0, 0, 8, 4],
	[2, 4, 8, 4, 2],
	[1, 2, 4, 2, 1]
], dtype=np.float64) / 42


BURKES = np.array([
	[0, 0, 0, 0, 0],
	[0, 0, 0, 8, 4],
	[2, 4, 8, 4, 2]
], dtype=np.float64) / 32


FALSE_FLOYD_STEINBERG = np.array([
	[0, 0, 0],
	[0, 0, 3],
	[0, 3, 2]
], dtype=np.float64) / 8


SIMPLE_2D = np.array([
	[0, 0, 0],
	[0, 0, 1],
	[0, 1, 0]
], dtype=np.float64) / 2


ONE_DIMENSIONAL = np.array([
	[0, 0, 1]
], dtype=np.float64)



#### BAYER MATRICES



BAYER_2 = generate_bayer_matrix(2)
BAYER_4 = generate_bayer_matrix(4)
BAYER_8 = generate_bayer_matrix(8)
BAYER_16 = generate_bayer_matrix(16)
BAYER_32 = generate_bayer_matrix(32)

CLUSTERED_DOT_4 = (
	np.array([
		[12,  5,  6, 13],
		[ 4,  0,  1,  7],
		[11,  3,  2,  8],
		[15, 10,  9, 14]
	], dtype=np.float64) + 0.5
) / 16

VOID_AND_CLUSTER = generate_void_and_cluster(
	shape=(64, 64),
	sigma=1.5,
	seed=42
)



#### NOISES

def generate_white_noise(shape, seed=None):
	rng = np.random.default_rng(seed)
	return rng.random(shape)

def generate_blue_noise(shape, seed=None):
	return generate_spectral_noise(shape, beta=1, seed=seed)


def generate_pink_noise(shape, seed=None):
	return generate_spectral_noise(shape, beta=-1, seed=seed)


def generate_red_noise(shape, seed=None):
	return generate_spectral_noise(shape, beta=-2, seed=seed)


def generate_violet_noise(shape, seed=None):
	return generate_spectral_noise(shape, beta=2, seed=seed)



#### KNUTH CLASSES


KNUTH_CLASS_MATRIX = np.array([
	[34, 48, 40, 32, 29, 15, 23, 31],
	[42, 58, 56, 53, 21,  5,  7, 10],
	[50, 62, 61, 45, 13,  1,  2, 18],
	[38, 46, 54, 37, 25, 17,  9, 26],
	[28, 14, 22, 30, 35, 49, 41, 33],
	[20,  4,  6, 11, 43, 59, 57, 52],
	[12,  0,  3, 19, 51, 63, 60, 44],
	[24, 16,  8, 27, 39, 47, 55, 36]
], dtype=np.int64)

KNUTH_DIFFUSION_KERNEL = np.array([
	[1, 2, 1],
	[2, 0, 2],
	[1, 2, 1]
], dtype=np.float64)





DIFFUSION_KERNELS = {
	"floyd_steinberg": FLOYD_STEINBERG,
	"atkinson": ATKINSON,
	"sierra": SIERRA,
	"sierra_two_rows": SIERRA_TWO_ROWS,
	"sierra_lite": SIERRA_LITE,
	"jarvis_judice_ninke": JARVIS_JUDICE_NINKE,
	"stucki": STUCKI,
	"burkes": BURKES,
	"false_floyd_steinberg": FALSE_FLOYD_STEINBERG,
	"simple_2d": SIMPLE_2D,
	"one_dimensional": ONE_DIMENSIONAL
}

ORDERED_KERNELS = {
	'bayer_2': BAYER_2,
	'bayer_4': BAYER_4,
	'bayer_8': BAYER_8,
	'bayer_16': BAYER_16,
	'bayer_32': BAYER_32,
	'clustered_dot_4': CLUSTERED_DOT_4,
	'void_and_cluster': VOID_AND_CLUSTER,
}


NOISE_KERNELS = {
	'white': generate_white_noise,
	'blue': generate_blue_noise,
	'pink_noise': generate_pink_noise,
	'red_noise': generate_red_noise,
	'violet_noise': generate_violet_noise
}

CLASS_MATRICES = {
	'knuth': KNUTH_DIFFUSION_KERNEL,
	'bayer_2': generate_bayer_class_matrix(2),
	'bayer_4': generate_bayer_class_matrix(4),
	'bayer_8': generate_bayer_class_matrix(8),
	'bayer_16': generate_bayer_class_matrix(16),
	'bayer_32': generate_bayer_class_matrix(32),
	'void_and_cluster_2': generate_void_and_cluster_class_matrix(2),
	'void_and_cluster_4': generate_void_and_cluster_class_matrix(4),
	'void_and_cluster_8': generate_void_and_cluster_class_matrix(8),
	'void_and_cluster_16': generate_void_and_cluster_class_matrix(16),
	'void_and_cluster_32': generate_void_and_cluster_class_matrix(32),
}