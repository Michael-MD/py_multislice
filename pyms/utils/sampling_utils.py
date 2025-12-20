"""
General functions for generating and finding trends in large data sets obtained through py_multislice
"""


import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Process
import pickle

def store_result(func):
	# stores return of func
	def f(*args, **kwargs):
		import pickle
		x = func(*args, **kwargs)
		f = open(func.__name__+'.pkl', 'wb')
		# f = open('Hn0s.pkl', 'wb')
		pickle.dump(x, f)
		f.close()

		return x
	return f

def save_as_pkl(filename, data):
	file = open(filename+'.pkl', 'wb')
	pickle.dump(data, file)
	file.close()

def load_pkl(filename):
	file = open(filename+'.pkl', 'rb')
	data = pickle.load(file)
	file.close()

	return data

def probe_parameter_space_multiprocessing(func, *args, **kwargs):
	""" 
	Collects samples from func based on args and returns grid on which evaluations occured.
	func: function to be sampled.
	*args: arrays containing parameter keyword as the first arguement and points to sample as the second arguement
	e.g. ['Z', np.linspace(1,20,20,dtype=int)] will draw samples for Z=1 to Z=20.
	**kwargs: inputs to func
	"""
	try:
		function_return_type = func.__annotations__["return"]
	except:
		function_return_type = float

	shape = list(sum([arg[1].shape for arg in args], ()))
	parameters_grid = np.empty(shape, dtype=np.ndarray)
	parameters_grid_eval = np.empty(shape, dtype=function_return_type)

	"""
	The following loops iterates the parameters_grid_eval positions,
	modifies the kwargs to the corresponding combination of parameters
	and passes it to func, the result is then stored in the corresponding 
	position in parameters_grid.
	"""
	for ind, _ in np.ndenumerate(parameters_grid):	# loop over slots in parameters_grid_eval
		for i, var in enumerate(ind):				# loop over indices
			kwargs[args[i][0]] = args[i][1][var]	# change kwargs depending on slot in parameters_grid_eval we are interested in
		parameters_grid[ind] = list(kwargs.values())

	parameters_grid = parameters_grid.flatten()
	parameters_grid_eval = parameters_grid_eval.flatten()

	with Pool() as pool:
		parameters_grid_eval = pool.starmap(func, parameters_grid)

	parameters_grid = parameters_grid.reshape(shape)
	parameters_grid_eval = np.asarray(parameters_grid_eval).reshape(shape)


	return parameters_grid,parameters_grid_eval

# @store_result
def probe_parameter_space(func, *args, **kwargs):
	""" 
	Collects samples from func based on args and returns grid on which evaluations occured.
	func: function to be sampled.
	*args: arrays containing parameter keyword as the first arguement and points to sample as the second arguement
	e.g. ['Z', np.linspace(1,20,20,dtype=int)] will draw samples for Z=1 to Z=20.
	**kwargs: inputs to func
	"""

	# Incorporate variying arguements into kwargs list, since we only want
	# to include the key, the value is set to anything.
	for arg in args:
		kwargs[arg[0]] = 1

	try:
		function_return_type = func.__annotations__["return"]
	except:
		function_return_type = float

	parameters_grid_eval = np.empty(
			list(sum([arg[1].shape for arg in args], ()))
		, dtype=function_return_type)
	parameters_grid = np.empty((*parameters_grid_eval.shape, len(args)), dtype=float)

	"""
	The following loops iterates the parameters_grid_eval positions,
	modifies the kwargs to the corresponding combination of parameters
	and passes it to func, the result is then stored in the corresponding 
	position in parameters_grid.
	"""
	for ind, _ in np.ndenumerate(parameters_grid_eval):	# loop over slots in parameters_grid_eval
		params = []
		for i, var in enumerate(ind):				# loop over indices
			params.append(args[i][1][var])
			kwargs[args[i][0]] = args[i][1][var]	# change kwargs depending on slot in parameters_grid_eval we are interested in
		parameters_grid_eval[ind] = func(**kwargs)
		parameters_grid[ind] = params
		# if save_file is not None:
			# save_as_pkl(save_file, [parameters_grid, parameters_grid_eval])

	return parameters_grid, parameters_grid_eval

# @store_result
def parameter_space_best_fit(parameters_grid, parameters_grid_eval, f_model, x0):
	# obtain fit for data using least squares fit, returns fit parameters according to specified model

	def e(model_params):
		"""
		populates parameters_grid_eval using f_model and model parameters and 
		finds the absolute squared error with parameters_grid.
		"""
		parameters_grid_model = np.empty(parameters_grid.shape)
		for ind, _ in np.ndenumerate(parameters_grid):
			parameters_grid_model[ind] = f_model(*model_params, *parameters_grid[ind])

		return np.sum(
				np.abs(parameters_grid_eval - parameters_grid_model)**2
			)

	from scipy.optimize import minimize
	return minimize(e, x0)



def mosaic(func,*args, **kwargs):
	"""
	creates mosaic based on two func which takes in two parameters and their range and 
	plots. Every combination is passed to func. 
	func is expected to output the same sized 2d array every time.
	"""
	if len(args) != 2:
		raise AttributeError('Two parameters must be specified to build a mosiac')

	# Incorporate variying arguements into kwargs list, since we only want
	# to include the key, the value is set to anything.
	kwargs[args[0][0]] = 1
	kwargs[args[1][0]] = 1

	# specify return type explicitly
	def tile_sample(**kwargs) -> np.ndarray:
		return func(**kwargs)

	_, parameters_grid_eval = probe_parameter_space(tile_sample, *args, **kwargs)
	parameters_grid_eval = np.array(parameters_grid_eval)
	gx, gy = parameters_grid_eval.shape
	px, py = parameters_grid_eval[0,0].shape

	mosaic_img = np.empty([px*gx, py*gy], dtype=float)
	for ind, _ in np.ndenumerate(parameters_grid_eval):
		sx, sy = np.asarray(ind)*np.asarray([px, py])
		ex, ey = sx+px,sy+py
		mosaic_img[sx:ex, sy:ey] = parameters_grid_eval[ind]

	# plot mosaic
	fig, ax = plt.subplots()
	im = ax.imshow(mosaic_img, extent=(0, gy*py, 0, gx*px))

	ax.set_ylabel(args[0][0])
	ax.set_xlabel(args[1][0])

	ax.set_xticks(np.asarray(range(gy))*py + py/2)
	ax.set_xticklabels(args[1][1])

	ax.set_yticks(ax.get_ylim()[1] - np.flip(range(gx))*px - px/2)
	ax.set_yticklabels(np.flip(args[0][1]))

	return fig, ax, im



def mosaic_grid(parameters_grid, parameters_grid_eval, param_1=None, param_2=None, p1ind=None, p2ind=None):
# def mosaic_grid(parameters_grid, parameters_grid_eval, args**kwargs):
	"""
	One can pass in parameters_grid and parameters_grid_eval which is a
	2d grid containing a set of sampled data and provide the set of values
	to the plotted. If none are specified then all parameter combinations are
	included in the tableau.
	"""
	...
	# Find indices of parameters 1 and 2
	# ind_count = 0
	# for i, v in enumerate(kwargs.values()):
	# 	if isinstance(v, list):
	# 		if ind_count == 0:
	# 			p1ind = i
	# 			param_1 = v
	# 		else:
	# 			p2ind = i
	# 			param_2 = v
			
	# 		ind_count += 1


	# if ind_count != 2:
	# 	raise Exception("Two parameters need to be variable.")


	# # Filter out of parameters_grid and parameters_grid_eval values not in param_1 and param_2.
	# # Get paramaters from grid
	# # p1 = np.asarray(parameters_grid)[...,0]
	# # p2 = np.asarray(parameters_grid)[...,1]

	# # # Create mask which excludes values not in param lists
	# # mask = np.asarray(p1.shape, dtype=bool)
	# # for ind, _ in np.ndenumerate(parameters_grid_eval):
	# # 	mask[ind] = (p1[ind] in param_1) and (p2[ind] in param_2)

	# # If no range of values is specified then include everything
	# # if param_1[1] is None:
	# # 	param_1[1] = p1[:,0]

	# # if param_2[1] is None:
	# # 	param_2[1] = p2[0,:]

	# # Pass in the filtered dataset to mosaic as usual
	# def f(**kwargs) -> np.ndarray:
	# 	in1 = kwargs[param_1[0]]
	# 	in2 = kwargs[param_2[0]]
	# 	# Get mask to extract single value
	# 	# mask = np.logical_and(p1 == in1, p2 == in2)
	# 	return parameters_grid_eval[mask][0]


	# return mosaic(
	# 			f,
	# 			param_1,
	# 			param_2,
	# 			**kwargs,
	# 		)
