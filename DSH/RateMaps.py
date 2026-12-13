"""Rate maps (e.g. velocity maps) from correlation maps: class RateMaps.

For every pixel and time, correlations measured at different lag times are reduced to one rate (a velocity,
or a relaxation rate) by DSH.CorrModels.rate_timetrace(), where the correlation models, their parameters
(d0, baseline, beta, fixed or fitted) and the fit options are described.

Output files, in the output folder of RateMaps (by default, the folder of the correlation maps):
    - _rateMap.dat : rates [time, row, column]
    - _rateMap_offset.dat, _rateMap_rate_err.dat, _rateMap_offset_err.dat, _rateMap_rss.dat : offsets of the fits,
      standard errors of rates and offsets, sums of squared residuals, [time, row, column]
    - _rateMap_<param>.dat, _rateMap_<param>_err.dat : values and standard errors of the parameters of the model
      fitted with mode 'free' ([time, row, column]) or 'pixel' ([1, row, column])
    - RateMapsConfig.ini : configuration of the correlation maps (as CorrMapsConfig.ini) and of the rate maps:
      options (section ratemap_parameters), metadata of the maps [time, row, column] (ratemap_metadata),
      values and errors of the parameters with mode 'global' (ratemap_global_params)
    - _displMap.dat, _rateMap_grad<axis>.dat, _displMap_grad<axis>.dat : displacements and gradients
      (CalcDisplacements(), CalcGradients()), [time, row, column]
    - analysis_log.txt : steps of the analysis, with their run times
"""
import os
import time
import logging
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from DSH import Config as cf
from DSH import MIfile as MI
from DSH import CorrMaps as CM
from DSH import SharedFunctions as sf
from DSH import CorrModels as CMod
from DSH import PostProcFunctions as ppf

logger = logging.getLogger(__name__)

CONFIG_FNAME = 'RateMapsConfig.ini'
PARAMS_SECTION = 'ratemap_parameters'
META_SECTION = 'ratemap_metadata'
GLOBAL_SECTION = 'ratemap_global_params'
# Results of CorrModels.rate_timetrace() saved as maps [time, row, column], whatever the parameters
OUTPUTS = ('rate', 'offset', 'rate_err', 'offset_err', 'rss')
# Default options of RateMaps (and of the section ratemap_parameters of configuration files)
DEFAULT_KW = {'corr_model': 'parabolic', 'q_value': 1.0, 'params': None, 't_range': None, 'out_folder': None,
              'both_signs': True, 'signed_lags': False, 'symm_only': False, 'consec_only': True, 'max_holes': 0,
              'mask_opening': None, 'conservative_cutoff': 0.3, 'generous_cutoff': 0.15, 'method': 'lstsq',
              'fit_corr': False, 'fit_yrange': None, 'global_sample': 256, 'max_ram_gb': 2.0}
# Memory used by the analysis of one correlation value (bytes), to size the blocks of pixels processed at once
_BYTES_PER_POINT = 80


def _get_kw_from_config(conf=None, section=PARAMS_SECTION):
    """Options of RateMaps.__init__() read from a DSH.Config object (missing options have their default values)"""
    kw = dict(DEFAULT_KW)
    if conf is None:
        return kw
    # No cast for params (a dict) and fit_yrange (bounds can be None): they are validated by RateMaps.__init__()
    casts = {'corr_model': str, 'q_value': float, 't_range': int, 'out_folder': str, 'both_signs': bool,
             'signed_lags': bool, 'symm_only': bool, 'consec_only': bool, 'max_holes': int, 'mask_opening': int,
             'conservative_cutoff': float, 'generous_cutoff': float, 'method': str, 'fit_corr': bool,
             'global_sample': int, 'max_ram_gb': float}
    for key in kw:
        kw[key] = conf.Get(section, key, kw[key], casts.get(key))
    return kw

def LoadFromConfig(ConfigFile, outFolder=None, corrFolder=None):
    """Loads a RateMaps object from a configuration file written by RateMaps.ExportConfiguration()
    (RateMapsConfig.ini, which also contains the configuration of the correlation maps)

    Parameters
    ----------
    ConfigFile : full path of the configuration file
    outFolder : output folder of the rate maps. If None, the one of the configuration file
    corrFolder : folder of the correlation maps. If None, the one of the configuration file

    Returns
    -------
    a RateMaps object, with the values of 'global' parameters if they are in the configuration file
    """
    config = cf.Config(ConfigFile)
    kw = _get_kw_from_config(config)
    if outFolder is not None:
        kw['out_folder'] = outFolder
    rate_maps = RateMaps(CM.LoadFromConfig(ConfigFile, corrFolder), **kw)
    glob = CMod._names_with_mode(rate_maps.paramSpecs, 'global')
    if (len(glob) > 0 and config.HasSection(GLOBAL_SECTION)):
        rate_maps.globalValues = {name: (config.Get(GLOBAL_SECTION, name, None, float),
                                         config.Get(GLOBAL_SECTION, name + '_err', np.nan, float)) for name in glob}
    return rate_maps

def _params_to_config(specs):
    """Specifications of the parameters (from CorrModels.validate_params()) as a dict that can be written
    in a configuration file (infinite bounds are written as None)"""
    return {name: {'value': spec['value'], 'mode': spec['mode'],
                   'bounds': [float(b) if np.isfinite(b) else None for b in spec['bounds']]}
            for name, spec in specs.items()}

def _compute_pixel_block(config_file, px_start, num_pixels, px_per_chunk):
    """Worker of RateMaps.ComputeMultiproc(): computes a block of consecutive pixels and writes them in the output files

    It runs in another process, so it only gets data that can be sent there (no open files):
    it loads its own RateMaps (and CorrMaps) from the configuration file written by the main process.

    Returns
    -------
    computation time (s)
    """
    start_time = time.time()
    rate_maps = LoadFromConfig(config_file)
    with warnings.catch_warnings():
        # already given by the main process
        warnings.filterwarnings('ignore', message='Lag times .* are not multiples', category=UserWarning)
        rate_maps._compute_block(px_start, num_pixels, px_per_chunk)
    rate_maps.corr_maps.CloseMaps()
    return time.time() - start_time


class RateMaps():
    """Class to compute rate maps (e.g. velocity maps) from correlation maps

    For every pixel and time, correlations measured at different lag times are reduced to one rate
    (a velocity, for the 'parabolic' and 'affine' models), by CorrModels.rate_timetrace().
    The options of the analysis are given once, to the constructor. Output files: see the module docstring
    """

    def __init__(self, corr_maps, corr_model='parabolic', q_value=1.0, params=None, t_range=None, out_folder=None,
                 both_signs=True, signed_lags=False, symm_only=False, consec_only=True, max_holes=0, mask_opening=None,
                 conservative_cutoff=0.3, generous_cutoff=0.15, method='lstsq', fit_corr=False, fit_yrange=None,
                 global_sample=256, max_ram_gb=2.0):
        """Initialize RateMaps

        Parameters
        ----------
        corr_maps : CorrMaps object with the correlation maps, their metadata and lag times
        corr_model : model relating correlations and displacements: CorrModels.CorrModel, or its name
                     'parabolic' | 'affine' : flow with a parabolic or affine velocity profile (rates are velocities)
                     'strexp' : stretched or compressed exponential decay, with stretching exponent beta
        q_value : scattering vector projected along the sample plane. Rates are in units of 1/q_value per second
                  (with q_value=1 and 'strexp', relaxation rates)
        params : parameters of the model (d0, baseline, and beta for 'strexp'), fixed or fitted:
                 dict {name: value or {'value': ..., 'mode': ..., 'bounds': [min, max]}}, see CorrModels.validate_params().
                 Modes: 'fixed' (default), 'free' (fitted at every pixel and time, needs fit_corr=True),
                 'pixel' (one value per pixel), 'global' (one value for all pixels and times, estimated on
                 global_sample pixels before the analysis: see EstimateGlobalParams()).
                 Default: d0=1, baseline=0, beta=1, all fixed
        t_range : restrict the analysis to frames [start, stop, step] of the correlation maps (list or tuple; stop < 0
                  or beyond the last frame: up to the last frame). If None, all frames. ValueError if it has no frames
        out_folder : folder of the output files. If None, the folder of the correlation maps
        both_signs : if True, fit correlations of every time t with both earlier and later times (c(t-tau, t)
                     and c(t, t+tau)), so that the rates are centered on t. This needs lag times multiple of the
                     image step of the correlation maps (e.g. not for maps coarse-grained in time with lags
                     shorter than the bins): otherwise, a warning is given, and only later times are used.
                     If False, only correlations with later times are used (symm_only is then ignored)
        signed_lags, symm_only, consec_only, max_holes, mask_opening, conservative_cutoff, generous_cutoff,
        method, fit_corr, fit_yrange : options of the fits, see CorrModels.rate_timetrace()
        global_sample : number of pixels used to estimate 'global' parameters (all pixels, if they are fewer)
        max_ram_gb : memory used (in each process) to analyze blocks of pixels at once, in GB
        """
        # Options are checked before storing corr_maps, which __del__ would close
        self.corrModel = CMod.CorrModel(corr_model)
        self.paramSpecs = CMod.validate_params(self.corrModel, params)
        self.method, self.fitYrange = CMod._validate_process_options(method, fit_corr, fit_yrange, self.paramSpecs)

        self.corr_maps = corr_maps
        self.outFolder = corr_maps.outFolder if out_folder is None else out_folder
        self.qValue = float(q_value)
        # copy (also of a tuple): the range given is never modified
        self.tRange = None if t_range is None else list(t_range)
        self.bothSigns = bool(both_signs)
        self.signedLags = bool(signed_lags)
        self.symmOnly = bool(symm_only)
        self.consecOnly = bool(consec_only)
        self.maxHoles = int(max_holes)
        self.maskOpening = None if mask_opening is None else int(mask_opening)
        self.conservativeCutoff = float(conservative_cutoff)
        self.generousCutoff = float(generous_cutoff)
        self.fitCorr = bool(fit_corr)
        self.globalSample = int(global_sample)
        self.maxRamGB = float(max_ram_gb)
        # Values and errors of the 'global' parameters, once estimated: {name: (value, error)}
        self.globalValues = None

        self._loaded_metadata = False

    def __repr__(self):
        return '<RateMaps class>'

    def __str__(self):
        str_res  = '\n|-----------------|'
        str_res += '\n| RateMaps class: |'
        str_res += '\n|-----------------+---------------'
        str_res += '\n| correlation maps: ' + str(self.corr_maps.outFolder)
        str_res += '\n| output folder   : ' + str(self.outFolder)
        str_res += '\n| model           : ' + str(self.corrModel.name) + ', q = ' + str(self.qValue)
        for name, spec in self.paramSpecs.items():
            str_res += '\n| ' + name.ljust(16) + ': ' + spec['mode'] + ', ' + str(spec['value'])
        str_res += '\n| time range      : ' + str(self.tRange)
        str_res += '\n| method          : ' + str(self.method) + (' (fit correlations)' if self.fitCorr else '')
        str_res += '\n|-----------------+---------------'
        return str_res

    def __del__(self):
        # The object may be incomplete, if __init__ raised an exception
        if hasattr(self, 'corr_maps'):
            self.corr_maps.CloseMaps()

    def GetLagtimes(self):
        """Lag times of the correlation maps used (image units, zero lag excluded)"""
        self._load_metadata()
        return list(self.lagList)
    def GetShape(self):
        """Shape of the rate maps [time, row, column]"""
        self._load_metadata()
        return list(self.mapMetaData['shape'])
    def ImageShape(self):
        return self.GetShape()[1:]
    def ImageWidth(self):
        return self.GetShape()[2]
    def ImageHeight(self):
        return self.GetShape()[1]
    def ImageNumber(self):
        return self.GetShape()[0]
    def GetMetadata(self):
        """Metadata of the rate maps (MIfile metadata, shape [time, row, column])"""
        self._load_metadata()
        return dict(self.mapMetaData)
    def GetFPS(self):
        """Frames per second of the rate maps"""
        return self.GetMetadata()['fps']
    def GetPixelSize(self):
        return self.GetMetadata()['px_size']
    def UsesBothSigns(self):
        """True if correlations with earlier and later times are fitted (see both_signs)"""
        self._load_metadata()
        return self._bothSigns

    def GetConfiguration(self):
        """Configuration of the rate maps, written by ExportConfiguration()

        Returns
        -------
        dict of sections {section_name : dict of options}: the configuration of the correlation maps
        (CorrMaps.GetConfiguration()), with the sections ratemap_parameters (options of the analysis),
        ratemap_metadata (metadata of the maps [time, row, column]) and, once estimated,
        ratemap_global_params (values of the 'global' parameters, and their errors <name>_err)
        """
        self._load_metadata()
        res = self.corr_maps.GetConfiguration()
        res[PARAMS_SECTION] = {'corr_model' : self.corrModel.name,
                               'q_value' : self.qValue,
                               'params' : _params_to_config(self.paramSpecs),
                               't_range' : list(self.tRange),
                               'out_folder' : self.outFolder,
                               'both_signs' : self.bothSigns,
                               'signed_lags' : self.signedLags,
                               'symm_only' : self.symmOnly,
                               'consec_only' : self.consecOnly,
                               'max_holes' : self.maxHoles,
                               'mask_opening' : self.maskOpening,
                               'conservative_cutoff' : self.conservativeCutoff,
                               'generous_cutoff' : self.generousCutoff,
                               'method' : self.method,
                               'fit_corr' : self.fitCorr,
                               'fit_yrange' : self.fitYrange,
                               'global_sample' : self.globalSample,
                               'max_ram_gb' : self.maxRamGB}
        res[META_SECTION] = dict(self.mapMetaData)
        if self.globalValues:
            res[GLOBAL_SECTION] = {}
            for name, (value, error) in self.globalValues.items():
                res[GLOBAL_SECTION][name] = value
                res[GLOBAL_SECTION][name + '_err'] = error
        return res

    def ExportConfiguration(self):
        """Writes the configuration (GetConfiguration()) in RateMapsConfig.ini, in the output folder

        Returns
        -------
        full path of the configuration file
        """
        if not os.path.isdir(self.outFolder):
            os.makedirs(self.outFolder)
        fname = os.path.join(self.outFolder, CONFIG_FNAME)
        cf.ExportDict(self.GetConfiguration(), fname)
        return fname

    def GetMaps(self, name='rate'):
        """Returns output maps as MIfile, with the metadata of RateMapsConfig.ini (in the output folder)

        Parameters
        ----------
        name : 'rate', 'offset', 'rate_err', 'offset_err', 'rss' (maps [time, row, column]),
               'displ' (displacements, see CalcDisplacements()), or the name of a parameter of the model fitted
               with mode 'free' ([time, row, column]) or 'pixel' ([1, row, column]), or that name + '_err' (its errors)

        Returns
        -------
        MIfile object
        """
        conf_fname = os.path.join(self.outFolder, CONFIG_FNAME)
        if not os.path.isfile(conf_fname):
            raise IOError('Configuration file ' + str(conf_fname) + ' not found')
        conf = cf.Config(conf_fname)
        metadata = conf.ToDict(section=META_SECTION)
        if name not in OUTPUTS + ('displ',):
            par_name = name[:-len('_err')] if name.endswith('_err') else name
            specs = CMod.validate_params(conf.Get(PARAMS_SECTION, 'corr_model', DEFAULT_KW['corr_model'], str),
                                       conf.Get(PARAMS_SECTION, 'params', None))
            if (par_name not in specs or specs[par_name]['mode'] not in ['free', 'pixel']):
                raise ValueError('No maps called ' + str(name) + ' in ' + str(self.outFolder) + '. Available maps: ' +
                                 ', '.join(OUTPUTS + ('displ',)) + ', and the parameters fitted with mode free or pixel')
            if specs[par_name]['mode'] == 'pixel':
                metadata['shape'] = [1] + list(conf.Get(META_SECTION, 'shape', None, int))[1:]
        fname = self._map_fname(name)
        if not os.path.isfile(fname):
            raise IOError('Map file ' + str(fname) + ' not found')
        return MI.MIfile(fname, metadata)

    def EstimateGlobalParams(self, force=False):
        """Estimates the parameters with mode 'global', which are then fixed for the analysis of all pixels

        They are fitted on a sample of global_sample pixels (on a regular grid; all pixels if they are fewer),
        together with the rates of all their times (and the parameters with modes 'free' and 'pixel'):
        see CorrModels.rate_timetrace(). Compute() and ComputeMultiproc() call it first.

        Parameters
        ----------
        force : if True, estimate the parameters again, even if they have already been estimated

        Returns
        -------
        dict {name: (value, standard error)} for the 'global' parameters (empty if there are none)
        """
        glob = CMod._names_with_mode(self.paramSpecs, 'global')
        if len(glob) == 0:
            self.globalValues = {}
        elif (self.globalValues is None or force):
            px_locs, num_pixels = self._global_sample_pixels()
            corr, lags, lag_flip = self._read_corr(px_locs, num_pixels)
            res = CMod.rate_timetrace(corr, lags, dt=self._lag_dt, lag_flip=lag_flip, corr_model=self.corrModel, q=self.qValue,
                                    params=self.paramSpecs, full_output=True, **self._fit_options())
            self.globalValues = {name: (float(res['params'][name]), float(res['params_err'][name])) for name in glob}
            logger.info('Global parameters estimated on {0} pixels: {1}'.format(corr.shape[0], self.globalValues))
        return dict(self.globalValues)

    def ProcessPixels(self, px_loc, num_pixels=1):
        """Computes the rates of consecutive pixels as functions of time, with CorrModels.rate_timetrace()

        The parameters with mode 'global' are estimated first (EstimateGlobalParams()), if they have not been yet

        Parameters
        ----------
        px_loc : [row, column] of the first pixel
        num_pixels : number of consecutive pixels to process (in row-major order, from px_loc), at least 1.
                     ValueError if they go beyond the last pixel of the maps

        Returns
        -------
        dict with the results of CorrModels.rate_timetrace() (see there), with the pixels on the first axis:
            'rate', 'offset', 'rate_err', 'offset_err', 'rss' : arrays [pixel, time]
            'mask' : boolean array [pixel, delay, time], data used in the fits
            'params', 'params_err' : dicts {name: value} of the parameters of the model (arrays [pixel, time] for 'free'
                       parameters, [pixel] for 'pixel' parameters, floats otherwise) and of their errors
            'lags', 'lag_flip', 'delays' : time delays, arranged as the rows of mask
            'times' : indexes of the frames of the correlation maps (the times of the rates)
        """
        row, col, num_pixels = int(px_loc[0]), int(px_loc[1]), int(num_pixels)
        n_rows, n_cols = self.ImageShape()
        # pixels beyond the last one would be read in the next frame of the correlation maps
        if not (0 <= row < n_rows and 0 <= col < n_cols and 1 <= num_pixels <= n_rows * n_cols - (row * n_cols + col)):
            raise ValueError('RateMaps.ProcessPixels(): {0} pixels from [{1}, {2}]: there must be at least one, all within '
                             'the maps ({3} rows, {4} columns)'.format(num_pixels, row, col, n_rows, n_cols))
        corr, lags, lag_flip = self._read_corr([[row, col]], num_pixels)
        res = CMod.rate_timetrace(corr, lags, dt=self._lag_dt, lag_flip=lag_flip, corr_model=self.corrModel, q=self.qValue,
                                params=self._fit_params(), full_output=True, **self._fit_options())
        for name, (_, error) in self.globalValues.items():
            res['params_err'][name] = error
        res['times'] = np.arange(*self.tRange)
        return res

    def Compute(self, return_maps=False):
        """Computes the rate maps of all pixels and saves them, with the other outputs (see the module docstring)

        The parameters with mode 'global' are estimated first (EstimateGlobalParams()). Pixels are then processed
        in blocks of consecutive pixels, as many as fit in max_ram_gb

        Parameters
        ----------
        return_maps : if True, return the rate maps

        Returns
        -------
        rate maps [time, row, column] if return_maps, None otherwise
        """
        self._load_metadata()
        with sf.LogAnalysisStep(self.outFolder, 'RateMaps.Compute', self._log_params()) as log_step:
            self.EstimateGlobalParams()
            if self.globalValues:
                log_step.Note('global parameters: ' + str(self.globalValues))
            self._prepare_outputs()
            self._compute_block(0, self._num_pixels())
        if return_maps:
            return self.GetMaps('rate').Read(closeAfter=True)

    def ComputeMultiproc(self, num_processes, px_per_chunk=None, return_maps=False):
        """Computes rate maps as Compute(), splitting the pixels among several processes

        Every process gets a block of consecutive pixels: it loads its own RateMaps (and CorrMaps) from
        RateMapsConfig.ini, written first by this process, and writes its pixels in the output files.
        This works with the 'spawn' start method of multiprocessing (Windows, macOS): scripts that call
        ComputeMultiproc() must protect their main code with  if __name__ == '__main__':

        Parameters
        ----------
        num_processes : number of processes (pixels are split in this many blocks)
        px_per_chunk : number of pixels processed by each process at a time.
                       If None, as many as fit in max_ram_gb (memory used by each process)
        return_maps : if True, return the rate maps

        Returns
        -------
        rate maps [time, row, column] if return_maps, None otherwise
        """
        self._load_metadata()
        log_params = dict(self._log_params(), num_processes=num_processes)
        with sf.LogAnalysisStep(self.outFolder, 'RateMaps.ComputeMultiproc', log_params) as log_step:
            self.EstimateGlobalParams()
            if self.globalValues:
                log_step.Note('global parameters: ' + str(self.globalValues))
            config_file = self._prepare_outputs()
            blocks = [b for b in np.array_split(np.arange(self._num_pixels()), max(1, int(num_processes))) if len(b) > 0]
            with ProcessPoolExecutor(max_workers=len(blocks)) as executor:
                futures = [executor.submit(_compute_pixel_block, config_file, int(b[0]), len(b), px_per_chunk) for b in blocks]
                for block, fut in zip(blocks, futures):
                    log_step.Note('pixels {0} to {1}: {2:.1f} s'.format(block[0], block[-1], fut.result()))
        if return_maps:
            return self.GetMaps('rate').Read(closeAfter=True)

    def CalcDisplacements(self, nan_interp='xy'):
        """Integrates rates (velocities) in time: displacements since the first frame, saved in _displMap.dat

        Parameters
        ----------
        nan_interp : 'z'|'xy'|'xyz'
                     remove NaNs by replacing them with the nearest valid value
                     'z': search for valid value along the z axis (same pixel, nearby times)
                     'xy': search for valid value in the xy plane (same time, nearby pixels)
                     'xyz': search for valid value in 3D (not recommended)

        Returns
        -------
        displacement maps [time, row, column]
        """
        with sf.LogAnalysisStep(self.outFolder, 'RateMaps.CalcDisplacements', {'nan_interp': nan_interp}):
            rate_mifile = self.GetMaps('rate')
            rate_data = rate_mifile.Read(closeAfter=True)
            if (nan_interp=='xyz'):
                rate_data = ppf.NearestReplace(rate_data)
            elif (nan_interp=='z'):
                for row in range(rate_data.shape[1]):
                    for col in range(rate_data.shape[2]):
                        cur_mask = np.isnan(rate_data[:,row,col])
                        if np.any(cur_mask) and not np.all(cur_mask):
                            rate_data[:,row,col][cur_mask] = np.interp(np.flatnonzero(cur_mask), np.flatnonzero(~cur_mask), rate_data[:,row,col][~cur_mask])
            elif (nan_interp=='xy'):
                for tidx in range(rate_data.shape[0]):
                    if not np.all(np.isnan(rate_data[tidx])):
                        rate_data[tidx] = ppf.NearestReplace(rate_data[tidx])
            dt = 1.0/rate_mifile.GetFPS()
            displ_data = np.cumsum(rate_data * dt, axis=0, dtype=np.float64).astype(rate_data.dtype)
            MI.MIfile(self._map_fname('displ'), rate_mifile.GetMetadata()).WriteData(displ_data)
        return displ_data

    def CalcGradients(self, axis=None):
        """Computes gradients of rates and displacements (if CalcDisplacements() was called),
        saved in _rateMap_grad<axis>.dat and _displMap_grad<axis>.dat

        Parameters
        ----------
        axis : None, int or tuple of ints: axes of the maps [time, row, column] along which gradients are computed.
               None: all axes. Gradients are per unit time (axis 0) or per unit length (axes 1 and 2, with the pixel size).
               Axes with only one frame (or pixel) are skipped, with a warning (a gradient needs two points)
        """
        if axis is None:
            axis = (0, 1, 2)
        elif np.ndim(axis) == 0:
            axis = (int(axis),)
        axis = tuple(int(a) % 3 for a in axis)
        # Pixel size of the maps: along x (columns). Maps coarse-grained with bin_y != bin_x (CorrMaps.CoarseGrain())
        # have pixels bin_y/bin_x times larger along y (rows)
        bin_y, bin_x = CM._coarsegrain_bins(self.corr_maps.coarseGrain)
        with sf.LogAnalysisStep(self.outFolder, 'RateMaps.CalcGradients', {'axis': list(axis)}) as log_step:
            for map_name, prefix in [('rate', '_rateMap'), ('displ', '_displMap')]:
                if (map_name == 'displ' and not os.path.isfile(self._map_fname('displ'))):
                    continue
                cur_mifile = self.GetMaps(map_name)
                map_data = cur_mifile.Read(closeAfter=True)
                px_size = cur_mifile.GetPixelSize()
                spacing = [1.0/cur_mifile.GetFPS(), px_size * bin_y / bin_x, px_size]
                for cur_ax in axis:
                    if map_data.shape[cur_ax] < 2:
                        msg = 'no gradient of the {0} maps along axis {1}: they have only one {2}'.format(map_name, cur_ax, 'frame' if cur_ax == 0 else 'pixel')
                        warnings.warn(msg, UserWarning, stacklevel=2)
                        log_step.Note(msg)
                        continue
                    grad = np.gradient(map_data, spacing[cur_ax], axis=cur_ax)
                    MI.MIfile(os.path.join(self.outFolder, prefix + '_grad' + str(cur_ax) + '.dat'), cur_mifile.GetMetadata()).WriteData(grad)

    # ------------------------------------------------------------------ internal

    def _load_metadata(self, force_reload=False):
        if (self._loaded_metadata and not force_reload):
            return
        cmap_stack = self.corr_maps.GetCorrMaps()
        # The zero lag (d0) is not needed: rate_timetrace() sets it to the value of d0
        self.lagList = sorted(int(lag) for lag in cmap_stack.IdxList if lag != 0)
        if len(self.lagList) == 0:
            raise IOError('No correlation maps with nonzero lag found in folder ' + str(self.corr_maps.outFolder))
        ref_mifile = cmap_stack.MIfiles[cmap_stack.IdxList.index(self.lagList[0])]
        cmap_shape = [int(s) for s in ref_mifile.GetShape()]
        t_range = [int(t) for t in ref_mifile.Validate_zRange(None if self.tRange is None else list(self.tRange))]
        # there are no frames beyond the last frame of the correlation maps
        t_range[1] = min(t_range[1], cmap_shape[0])
        if (t_range[2] < 1 or len(range(*t_range)) == 0):
            raise ValueError('RateMaps: no frames in t_range ' + str(self.tRange) + ' (the correlation maps have ' +
                             str(cmap_shape[0]) + ' frames)')
        self.tRange = t_range
        # Correlation maps have one frame every imgStep images, while lag times are in image units
        self._imgStep = int(self.corr_maps.imgRange[2])
        self._corrFPS = ref_mifile.GetFPS()
        self._lag_dt = 1.0/(self._corrFPS * self._imgStep)
        self._bothSigns = self.bothSigns
        if self.bothSigns:
            not_multiple = [lag for lag in self.lagList if lag % self._imgStep != 0]
            if len(not_multiple) > 0:
                warnings.warn('Lag times {0} are not multiples of the image step of the correlation maps ({1}): '
                              'correlations with earlier times are not available, only later times are used '
                              '(both_signs=False)'.format(not_multiple, self._imgStep), UserWarning, stacklevel=3)
                self._bothSigns = False
        self.mapMetaData = {'hdr_len' : 0,
                            'shape' : [len(range(*self.tRange)), cmap_shape[1], cmap_shape[2]],
                            'px_format' : 'f',
                            'fps' : self._corrFPS / self.tRange[2],
                            'px_size' : ref_mifile.GetPixelSize()}
        self._loaded_metadata = True

    def _num_pixels(self):
        return self.ImageHeight() * self.ImageWidth()

    def _fit_options(self):
        return {'signed_lags' : self.signedLags, 'symm_only' : self.symmOnly, 'consec_only' : self.consecOnly,
                'max_holes' : self.maxHoles, 'mask_opening' : self.maskOpening,
                'conservative_cutoff' : self.conservativeCutoff, 'generous_cutoff' : self.generousCutoff,
                'method' : self.method, 'fit_corr' : self.fitCorr, 'fit_yrange' : self.fitYrange}

    def _fit_params(self):
        """Specifications of the parameters for the analysis of the pixels: 'global' parameters fixed to their estimates"""
        self.EstimateGlobalParams()
        specs = {name: dict(spec) for name, spec in self.paramSpecs.items()}
        for name, (value, _) in self.globalValues.items():
            specs[name] = {'value': value, 'mode': 'fixed', 'bounds': specs[name]['bounds']}
        return specs

    def _log_params(self):
        fitted = {name: spec['mode'] for name, spec in self.paramSpecs.items() if spec['mode'] != 'fixed'}
        return {'corr_model': self.corrModel.name, 'q_value': self.qValue, 'fitted_params': fitted,
                'method': self.method, 'fit_corr': self.fitCorr, 'shape': self.GetShape(),
                'corr_maps': self.corr_maps.outFolder}

    def _global_sample_pixels(self):
        """Pixels used to estimate the 'global' parameters: (list of locations, consecutive pixels per location)"""
        n_rows, n_cols = self.ImageShape()
        if n_rows * n_cols <= self.globalSample:
            return [[0, 0]], n_rows * n_cols
        # regular grid of about globalSample pixels
        n_y = int(np.clip(np.round(np.sqrt(self.globalSample * n_rows / n_cols)), 1, n_rows))
        n_x = int(np.clip(np.round(self.globalSample / n_y), 1, n_cols))
        rows = np.unique(np.round(np.linspace(0, n_rows-1, n_y)).astype(int))
        cols = np.unique(np.round(np.linspace(0, n_cols-1, n_x)).astype(int))
        return [[int(r), int(c)] for r in rows for c in cols], 1

    def _read_corr(self, px_locs, num_pixels=1):
        """Reads correlations of pixels, arranged for CorrModels.rate_timetrace()

        Parameters
        ----------
        px_locs : list of [row, column] locations
        num_pixels : number of consecutive pixels read from each location

        Returns
        -------
        corr : array [pixel, delay, time] (float32 for maps saved as float32). With both signs (see both_signs):
               delays -lags[-1], ..., -lags[0], 0, lags[0], ..., lags[-1], otherwise 0, lags[0], ..., lags[-1]
               (values at zero delay are not read: rate_timetrace() sets them to d0)
        lags, lag_flip : lists of time delays (image units) and of their signs (True for c(t-tau, t)), one per row of corr
        """
        self._load_metadata()
        lags = list(self.lagList)
        n_lag = len(lags)
        t_start, t_stop, t_step = self.tRange
        times = list(range(t_start, t_stop, t_step))
        if self._bothSigns:
            if t_step == 1:
                # c(t-tau, t) is c(t', t'+tau) at t'=t-tau: read every frame once, and shift it in memory
                lag_frames = [lag // self._imgStep for lag in lags]
                first_read = max(0, t_start - max(lag_frames))
                raw = self.corr_maps.GetCorrValues(px_locs, list(range(first_read, t_stop)), lags, do_squeeze=False,
                                                   readConsecutive=num_pixels)
                corr = np.full((raw.shape[0], 2*n_lag+1, len(times)), np.nan, dtype=raw.dtype)
                corr[:, n_lag+1:, :] = raw[:, :, t_start-first_read:]
                for lidx, lag_fr in enumerate(lag_frames):
                    first_t = max(t_start, lag_fr)
                    if first_t < t_stop:
                        corr[:, n_lag-1-lidx, first_t-t_start:] = raw[:, lidx, first_t-lag_fr-first_read:t_stop-lag_fr-first_read]
            else:
                # frames shifted by the lag are not among the frames read: read them for every lag
                read_lags = lags[::-1] + lags
                raw = self.corr_maps.GetCorrValues(px_locs, times, read_lags, lagFlip=[True]*n_lag + [False]*n_lag,
                                                   do_squeeze=False, readConsecutive=num_pixels)
                corr = np.insert(raw, n_lag, np.nan, axis=1)
            return corr, lags[::-1] + [0] + lags, [True]*n_lag + [False]*(n_lag+1)
        else:
            raw = self.corr_maps.GetCorrValues(px_locs, times, lags, do_squeeze=False, readConsecutive=num_pixels)
            return np.insert(raw, 0, np.nan, axis=1), [0] + lags, [False]*(n_lag+1)

    def _block_pixels(self):
        """Number of pixels analyzed at once, to use about maxRamGB of memory"""
        n_delays = (2 if self._bothSigns else 1) * len(self.lagList) + 1
        return max(1, int(self.maxRamGB * 1e9 / (_BYTES_PER_POINT * n_delays * self.ImageNumber())))

    def _map_fname(self, name):
        if name == 'rate':
            return os.path.join(self.outFolder, '_rateMap.dat')
        elif name == 'displ':
            return os.path.join(self.outFolder, '_displMap.dat')
        else:
            return os.path.join(self.outFolder, '_rateMap_' + name + '.dat')

    def _output_maps(self):
        """dict {name: number of frames} of the output maps of Compute()"""
        n_t = self.ImageNumber()
        res = {name: n_t for name in OUTPUTS}
        for name, spec in self.paramSpecs.items():
            if spec['mode'] in ['free', 'pixel']:
                res[name] = res[name + '_err'] = (n_t if spec['mode'] == 'free' else 1)
        return res

    def _prepare_outputs(self):
        """Writes the configuration and creates the output files (to be filled by _compute_block()).
        Returns the full path of the configuration file"""
        config_file = self.ExportConfiguration()
        for name, n_frames in self._output_maps().items():
            out_map = np.memmap(self._map_fname(name), dtype=np.float32, mode='w+', shape=(n_frames, self._num_pixels()))
            out_map.flush()
            del out_map
        return config_file

    def _compute_block(self, px_start, num_pixels, px_per_chunk=None):
        """Computes consecutive pixels (by chunks of px_per_chunk pixels, default: _block_pixels())
        and writes them in the output files created by _prepare_outputs()"""
        self._load_metadata()
        chunk = self._block_pixels() if px_per_chunk is None else max(1, int(px_per_chunk))
        out_maps = self._output_maps()
        tot_px = self._num_pixels()
        for cur_start in range(px_start, px_start + num_pixels, chunk):
            cur_num = min(chunk, px_start + num_pixels - cur_start)
            res = self.ProcessPixels([int(i) for i in np.unravel_index(cur_start, self.ImageShape())], cur_num)
            for name, n_frames in out_maps.items():
                if name in OUTPUTS:
                    values = res[name]
                elif name.endswith('_err'):
                    values = res['params_err'].get(name[:-len('_err')], np.nan)
                else:
                    values = res['params'][name]
                values = np.broadcast_to(np.reshape(values, (cur_num, -1)) if np.ndim(values) > 0 else values, (cur_num, n_frames))
                out_map = np.memmap(self._map_fname(name), dtype=np.float32, mode='r+', shape=(n_frames, tot_px))
                out_map[:, cur_start:cur_start+cur_num] = values.T
                out_map.flush()
                del out_map
