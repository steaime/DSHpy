import numpy as np
from scipy import signal
from scipy import ndimage as nd
from DSH import SharedFunctions as sf

class Kernel():
    """ Class defining convolution kernels """
    
    class GaussParams:
        """ Parameters specific to Gaussian kernels
        """
        def __init__(self, sigma):
            """
            Parameters
            ----------
            sigma : tuple, std deviation of the Gaussian in each direction
                    (dimension must match with the kernel dimension)
            """
            self.sigma = sigma
            
        def ToDict(self):
            return {'sigma' : self.sigma}
    
    def __init__(self, kernel_specs=None):
        """ Initialize kernel

        Parameters
        ----------
        kernel_specs : dict with kernel specs
        """
        
        self.Type = None
        self.Shape = None
        self.Dimensions = 0
        self.KernelParams = None
        self.Padding = False
        self.convolveMode = 'valid'
        self.convolve_kwargs = {}
        if (kernel_specs is not None):
            self.FromDict(kernel_specs)
            
    def __repr__(self):
        str_res = '<Kernel [' + str(self.Dimensions) + 'D ' + str(self.Type) + ']'
        if self.Shape is not None:
            str_res += ', ' + 'x'.join(map(str, self.Shape))
        if self.Padding:
            str_res += ', pad'
        else:
            str_res += ', no pad'
        str_res += '>'
        return str_res
    
    def __str__(self):
        str_res = '<Kernel [' + str(self.Dimensions) + 'D ' + str(self.Type) + ']'
        if self.Shape is not None:
            str_res += ', ' + 'x'.join(map(str, self.Shape))
            if self.Type=='Gauss':
                str_res += ', s=(' + ';'.join(map(str, self.KernelParams.sigma)) + ')'
        if self.Padding:
            str_res += ', pad'
        else:
            str_res += ', no pad'
        str_res += '>'
        return str_res
    
    def FromDict(self, dict_source):
        """ Initialize kernel from dictionnary        

        Parameters
        ----------
        dict_source : dict. Must have the following keys: ['shape', 'type', 'padding']
        """
        assert ('shape' in dict_source and 'type' in dict_source and 'padding' in dict_source), 'Source dict missing required keys'
        
        _shape   = sf.StrParse(dict_source['shape'], int)
        _type    = str(dict_source['type'])
        _padding = sf.StrParse(dict_source['padding'], bool)
        if (_type.lower()=='gauss'):
            assert 'sigma' in dict_source, 'Gaussian kernel dict missing sigma key'
            _params = {'sigma':sf.StrParse(dict_source['sigma'], float)}
        else:
            _params = {}
        if 'n_dim' in dict_source:
            n_dim = int(dict_source['n_dim'])
        else:
            n_dim = len(_shape)
        _conv_kwargs = {}
        if 'convolve_kwargs' in dict_source:
            _conv_kwargs.update(sf.StrParse(dict_source['convolve_kwargs']))
        
        self.Initialize(_shape, _type, _params, n_dim, _padding, _conv_kwargs)
    
    def Initialize(self, shape, kernel_type, params={}, n_dim=2, padding=False, convolve_kwargs={}):
        """ Initialize kernel

        Parameters
        ----------
        shape       : integer or tuple of integers, shape of the output kernel matrix.
                      entries must be odd integers
                      if tuple, number of entries must match dimensions (n_dim)
                      if single integer, a tuple of size n_dim with repeated value will be generated
        kernel_type : string, type of kernel. Supported types: ['Gauss', 'flat']
        params      : dict with type-dependent parameters 
        n_dim       : dimensions. Currently only n_dim=2 is supported
        padding     : boolean. If True convolution will be performed using 'same' mode
                      otherwise, only 'valid' convolutions will be accepted (smaller output)
        convolve_kwargs : dict with additional parameters to be passed to scipy.signal.convolve2d
        """
        
        # Type names are case-insensitive ('Flat', 'flat', 'gauss', ...); stored as 'Gauss' or 'flat'
        _types = {'gauss': 'Gauss', 'flat': 'flat'}
        assert str(kernel_type).lower() in _types, 'Kernel type "' + str(kernel_type) + '" not supported'
        kernel_type = _types[str(kernel_type).lower()]
        # copy, so that the (mutable) default argument and the caller's dict are never modified
        convolve_kwargs = dict(convolve_kwargs)

        self.Type = kernel_type
        self.Shape = sf.CheckIterableVariable(shape, n_dim, cast_type=int)
        self.Dimensions = n_dim
        self.Center = np.true_divide(np.subtract(self.Shape, 1), 2)
        
        if (kernel_type=='Gauss'):
            self.KernelParams = self.GaussParams(sf.CheckIterableVariable(params['sigma'], n_dim))
        elif (kernel_type=='flat'):
            self.KernelParams = None
        
        self.SetPadding(padding)
        
        if 'boundary' not in convolve_kwargs:
            convolve_kwargs['boundary'] = 'fill'
        if 'fillvalue' not in convolve_kwargs:
            convolve_kwargs['fillvalue'] = 0
        self.convolve_kwargs = convolve_kwargs
        
    def SetPadding(self, new_padding):
        self.Padding = new_padding
        if new_padding:
            self.convolveMode = 'same'
        else:
            self.convolveMode = 'valid'
    
    def ToDict(self):
        res = {'shape'  : self.Shape,
               'type'   : self.Type,
               'n_dim'  : self.Dimensions,
               }
        if self.KernelParams is not None:
            res.update(self.KernelParams.ToDict())
        res.update({'padding': self.Padding,
                   'convolveMode': self.convolveMode,
                   'convolve_kwargs': self.convolve_kwargs})
        return res
    
    def ToMatrix(self):
        """Computes the convolution kernel for ROI computation
        """
        
        assert self.Type is not None, 'Kernel not initialized'
        
        if (self.Type=='flat'):
            kerND = np.ones(self.Shape)
        else:
            coords = []
            for i in range(self.Dimensions):
                coords.append(np.subtract(np.asarray(range(self.Shape[i])), self.Center[i]))
            grid = np.meshgrid(*coords, indexing='ij')
            if (self.Type=='Gauss'):
                kerND = np.zeros_like(grid[0])
                for i in range(self.Dimensions):
                    kerND -= np.divide(np.square(grid[i]), 2*np.square(self.KernelParams.sigma[i]))
                kerND = np.exp(kerND)
            else:
                raise ValueError('Kernel type "' + str(self.Type) + '" not supported')
        # Whatever kernel we are using, let's normalize so that weights has unitary integral
        kerND = np.true_divide(kerND, np.sum(kerND))
        return kerND
            
    def ToSeparable(self):
        """1D kernels, one per axis, whose outer product is ToMatrix() (Gauss and flat kernels are separable)

        Returns
        -------
        list of 1D arrays (each normalized to unit sum)
        """
        assert self.Type is not None, 'Kernel not initialized'
        res = []
        for i in range(self.Dimensions):
            if (self.Type=='flat'):
                cur_ker = np.ones(self.Shape[i])
            else:
                cur_ker = np.exp(-np.square(np.arange(self.Shape[i]) - self.Center[i]) / (2*np.square(self.KernelParams.sigma[i])))
            res.append(cur_ker / np.sum(cur_ker))
        return res

    def Convolve(self, imgInput):
        """Convolution of a 2D image with the kernel, without normalization at the edges

        The same as scipy.signal.convolve2d(imgInput, self.ToMatrix(), mode=self.convolveMode, **self.convolve_kwargs),
        computed with one 1D convolution per axis (ToSeparable()): about 15 times faster for 11x11 kernels.
        Kernels with even sizes, or convolve_kwargs other than zero padding, use convolve2d.
        Without padding ('valid' convolution), the image must be at least as large as the kernel along every axis:
        ValueError otherwise (convolve2d would swap image and kernel, if the image is smaller along every axis)

        Parameters
        ----------
        imgInput : 2D array

        Returns
        -------
        2D float array: same shape as imgInput if self.Padding, otherwise smaller by the kernel size minus 1
        """
        if (self.convolveMode=='valid' and any(int(n_img) < int(n_ker) for n_img, n_ker in zip(np.shape(imgInput), self.Shape))):
            raise ValueError('Kernel.Convolve(): image of shape {0} smaller than the kernel ({1}): without padding, '
                             'images must be at least as large as the kernel'.format(tuple(np.shape(imgInput)), 'x'.join(map(str, self.Shape))))
        separable = (self.Dimensions == 2 and all(int(n) % 2 == 1 for n in self.Shape) and
                     self.convolve_kwargs.get('boundary', 'fill') == 'fill' and float(self.convolve_kwargs.get('fillvalue', 0)) == 0 and
                     set(self.convolve_kwargs.keys()) <= {'boundary', 'fillvalue'})
        if not separable:
            return signal.convolve2d(imgInput, self.ToMatrix(), mode=self.convolveMode, **self.convolve_kwargs)
        res = np.asarray(imgInput, dtype=float)
        for axis, cur_ker in enumerate(self.ToSeparable()):
            res = nd.convolve1d(res, cur_ker, axis=axis, mode='constant', cval=0.0)
        if (self.convolveMode=='valid'):
            hy, hx = (int(self.Shape[0])-1)//2, (int(self.Shape[1])-1)//2
            res = res[hy:res.shape[0]-hy, hx:res.shape[1]-hx]
        return res

    def ConvolveImage(self, imgInput):
        """Convolves an image with the kernel (Convolve()), normalized at the edges if self.Padding
        (so that the convolution of a constant image is constant)

        Parameters
        ----------
        imgInput : 2D array to be convolved

        Returns
        -------
        a 2D array with the convolution result
        """
        imgRes = self.Convolve(imgInput)
        if (self.convolveMode=='same'):
            imgRes /= self.Convolve(np.ones_like(imgInput, dtype=float))
        return imgRes
    
    def Copy(self):
        return Kernel(kernel_specs=self.ToDict())