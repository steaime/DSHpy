import os
import logging
import warnings
import tempfile
import numpy as np
import time
from DSH import Kernel as DSHker
from DSH import Config as cf
from DSH import MIfile as MI
from DSH import MIstack as MIs
from DSH import SharedFunctions as sf

logger = logging.getLogger(__name__)

# Section of the configuration of coarse-grained correlation maps (CorrMaps.CoarseGrain())
COARSEGRAIN_SECTION = 'coarsegrain_parameters'
# types of its entries (source_folder: str)
_COARSEGRAIN_TYPES = {'bin_x': int, 'bin_y': int, 'bin_t': int, 'bin_tau': int, 't_range': int, 'crop_roi': int,
                      'source_lags': int, 'source_img_range': int, 'source_lags_used': int, 'frame_centers': float}


def LoadFromConfig(ConfigFile, outFolder=None):
    """Loads a CorrMaps object from a config file like the one exported with CorrMaps.ExportConfiguration()

    Parameters
    ----------
    ConfigFile : full path of the config file to read
    outFolder : folder containing correlation maps.
                if None, the value from the config file will be used
                if not None, the value from the config file will be discarded

    Returns
    -------
    a CorrMaps object with an "empty" image MIfile (containing metadata but no actual image data).
    Coarse-grained correlation maps (section [coarsegrain_parameters], see CorrMaps.CoarseGrain()) are loaded
    with their coarse-graining parameters
    """
    config = cf.Config(ConfigFile)
    if (outFolder is None):
        outFolder = config.Get('corrmap_parameters', 'out_folder')
    kernel_specs = DSHker.Kernel(config.ToDict(section='kernel'))
    coarse_grain = None
    if config.HasSection(COARSEGRAIN_SECTION):
        coarse_grain = {key: config.Get(COARSEGRAIN_SECTION, key, cast_type=_COARSEGRAIN_TYPES.get(key, None))
                        for key in config.ToDict(section=COARSEGRAIN_SECTION)}
    return CorrMaps(MI.MIfile(None,config.ToDict(section='imgs_metadata')),\
                            outFolder, config.Get('corrmap_parameters', 'lags', [], int),\
                            kernel_specs, config.Get('corrmap_parameters', 'img_range', None, int),\
                            config.Get('corrmap_parameters', 'crop_roi', None, int), coarse_grain=coarse_grain)


def _corrmap_fname(folder, lag):
    """Name of the file of the correlation maps of a lag (lag 0: d0, the contrast)"""
    return os.path.join(folder, 'CorrMap_d0.dat' if lag == 0 else 'CorrMap_d' + str(int(lag)).zfill(4) + '.dat')


def _coarsegrain_bins(coarse_grain):
    """Bins (bin_y, bin_x) of coarse-grained correlation maps with respect to the maps computed from the images:
    the products of the bins of all the coarse-graining steps (coarse_grain, and the source_coarse_grain of maps
    coarse-grained more than once). (1, 1) if coarse_grain is None"""
    bin_y, bin_x = 1, 1
    while coarse_grain is not None:
        bin_y *= int(coarse_grain['bin_y'])
        bin_x *= int(coarse_grain['bin_x'])
        coarse_grain = coarse_grain.get('source_coarse_grain', None)
    return bin_y, bin_x


class CorrMaps():
    """ Class to compute correlation maps from a MIfile """
    
    def __init__(self, MIin, outFolder, lagList, convKernel, imgRange=None, cropROI=None, coarse_grain=None):
        """Initialize CorrMaps
                
        Parameters
        ----------
        MIin       : input multi image file (MIfile class) or stack of files (MIstack class)
                     both inputs can be used equivalently. If a stack is given, it will be considered
                     as a 't' type stack
        outFolder  : output folder path. If the directory doesn't exist, it will be created
        lagList    : list of lagtimes (in image units, regardless the step specified in imgRange).
                     Lag 0 is ignored, with a warning: the contrast (d0, CorrMap_d0.dat) is computed anyway
                     (see Compute()), while the correlation map of lag 0 would be 1 everywhere
        convKernel : DSH.Kernel object
        imgRange   : range of images to be analyzed [start_idx, end_idx, step_idx]
                     if None, all images will be analyzed
        cropROI    : ROI to be analyzed: [topleftx, toplefty, width, height]
                     if None, full images will be analyzed
        coarse_grain : None, or dict with the parameters of coarse-grained maps (see CoarseGrain()).
                     Coarse-grained maps have one frame every imgRange[2] images, and they are smaller
                     than the maps computed from the images by the bins
        """
        self.MIinput = MIin
        self.outFolder = outFolder
        # Lag 0 would write its correlation maps (1 everywhere) in CorrMap_d0.dat, in place of the contrast
        if any(lag == 0 for lag in lagList):
            warnings.warn('CorrMaps: lag 0 removed from the lag times (the contrast, d0, is always computed)', UserWarning, stacklevel=2)
        self.lagList = [lag for lag in lagList if lag != 0]
        self.numLags = len(self.lagList)
        self.imgRange = sf.ValidateRange(imgRange, MaxVal=self.MIinput.ImageNumber(), MinVal=0, replaceNone=True)
        self.imgNumber = len(list(range(*self.imgRange)))
        self.CalcImageIndexes()
        self.cropROI = self.MIinput.ValidateROI(cropROI)
        if (self.cropROI is None):
            # cast to int: MIfile sizes are np.uint64, and uint64 - int gives float64
            self.inputShape = [len(self.UniqueIdx), int(self.MIinput.ImageHeight()), int(self.MIinput.ImageWidth())]
        else:
            self.inputShape = [len(self.UniqueIdx), int(self.cropROI[3]), int(self.cropROI[2])]
        self.Kernel = convKernel
        if (convKernel.Padding):
            self.outputShape = [self.imgNumber, self.inputShape[1], self.inputShape[2]]
        else:
            self.outputShape = [self.imgNumber, self.inputShape[1] - convKernel.Shape[0] + 1, self.inputShape[2] - convKernel.Shape[1] + 1]
        px_size = self.MIinput.GetPixelSize()
        self.coarseGrain = None
        if coarse_grain is not None:
            self.coarseGrain = dict(coarse_grain)
            cg_roi = self.coarseGrain['crop_roi']
            self.outputShape = [self.imgNumber, int(cg_roi[3]) // int(self.coarseGrain['bin_y']), int(cg_roi[2]) // int(self.coarseGrain['bin_x'])]
            # bins of all the coarse-graining steps (maps can be coarse-grained more than once).
            # With bin_y != bin_x, px_size is the size along x
            px_size *= _coarsegrain_bins(self.coarseGrain)[1]
        self.outMetaData = {
                'hdr_len' : 0,
                'shape' : self.outputShape,
                'px_format' : 'f',
                'fps' : self.MIinput.GetFPS()*1.0/self.imgRange[2],
                'px_size' : px_size
                }

        self.cmapStack = None

    def __repr__(self):
        return '<CorrMaps class>'
    
    def __str__(self):
        str_res  = '\n|-----------------|'
        str_res += '\n| CorrMaps class: |'
        str_res += '\n|-----------------+---------------'
        str_res += '\n| MI input        : ' + str(self.MIinput.__repr__())
        str_res += '\n| output folder   : ' + str(self.outFolder)
        str_res += '\n| lag times (' + str(self.numLags).zfill(2) + ')  : ' 
        lag_per_row = 20
        if (self.numLags <= lag_per_row):
            str_res += str(self.lagList)
        else:
            str_res += '['
            for i in range(0, self.numLags):
                if (i % lag_per_row == 0):
                    str_res += '\n|                    '
                str_res += str(self.lagList[i]) + ', '
            str_res = str_res[:-2] + ']'
        str_res += '\n| image range     : ' + str(self.imgRange)
        str_res += '\n| crop ROI        : ' + str(self.cropROI)
        str_res += '\n| Kernel          : ' + str(self.Kernel)
        if self.coarseGrain is not None:
            str_res += '\n| coarse-grained  : bin_x=' + str(self.coarseGrain['bin_x']) + ', bin_y=' + str(self.coarseGrain['bin_y']) +\
                       ', bin_t=' + str(self.coarseGrain['bin_t']) + ', bin_tau=' + str(self.coarseGrain['bin_tau']) +\
                       ', from ' + str(self.coarseGrain['source_folder'])
        str_res += '\n|-----------------+---------------'
        return str_res
    
    def __del__(self):
        self.CloseMaps()

    def CalcImageIndexes(self):
        """Populates the array of image indexes to be loaded (based on self.imgRange e self.lagList)
            and the array that associates each couple of image (t, t+tau) to a couple of indexes (i, j) in self.UniqueIdx
        """
        # This will contain the image positions in Intensity that need to be correlated at time t and lagtime tau
        self.imgIdx = np.empty([self.imgNumber, self.numLags, 2], dtype=np.int32)
        # This is the list of "reference" images
        t1_list = list(range(*self.imgRange))
        # This is the list of unique image times that will populate the Intensity array
        self.UniqueIdx = []
        # Let's set the first self.imgNumber elements of this list with t1 image indexes:
        for cur_t in t1_list:
            self.UniqueIdx.append(cur_t)
        # position of every image index in self.UniqueIdx (a dict: list.index() made this quadratic)
        pos = {t: i for i, t in enumerate(self.UniqueIdx)}
        # Now let's populate it with eventual t2 image indexes that are not already in there:
        for tidx in range(self.imgNumber):
            cur_t1 = t1_list[tidx]
            for lidx in range(self.numLags):
                self.imgIdx[tidx, lidx, 0] = tidx
                cur_t2 = cur_t1 + self.lagList[lidx]
                if cur_t2 < self.MIinput.ImageNumber():
                    if cur_t2 not in pos:
                        pos[cur_t2] = len(self.UniqueIdx)
                        self.UniqueIdx.append(cur_t2)
                    self.imgIdx[tidx, lidx, 1] = pos[cur_t2]
                else:
                    self.imgIdx[tidx, lidx, 1] = -1
    
    def GetConfiguration(self, cmapcalc_params=None):
        """Configuration of the correlation maps, written by ExportConfiguration()

        Returns
        -------
        dict of sections {section_name : dict of options}
        """
        dict_to_exp = {'imgs_metadata' : self.MIinput.GetMetadata(section='MIfile'),
                       'corrmap_metadata' : self.outMetaData,
                       'corrmap_parameters' : {'out_folder' : self.outFolder,
                                               'lags' : self.lagList,
                                               'img_range' : self.imgRange,
                                               'crop_roi' : self.cropROI
                                               },
                        'kernel' : self.Kernel.ToDict(),
                       }
        if self.coarseGrain is not None:
            dict_to_exp[COARSEGRAIN_SECTION] = dict(self.coarseGrain)
        if cmapcalc_params is not None:
            dict_to_exp['cmapcalc_parameters'] = cmapcalc_params
        return dict_to_exp

    def ExportConfiguration(self, cmapcalc_params=None):
        sf.CheckCreateFolder(self.outFolder)
        cf.ExportDict(self.GetConfiguration(cmapcalc_params), os.path.join(self.outFolder, 'CorrMapsConfig.ini'))
        
    def Compute(self, silent=True, return_maps=False, save_tRange=None, save_autocorr=True, trim_endNaNs=False, write_chunk=100):
        """Computes correlation maps

        Parameters
        ----------
        silent : bool. If set to False, procedure will print to output every time steps it goes through.
                 otherwise, it will run silently
        return_maps : bool. If set to True, procedure will return the array with correlation maps.
                 Warning: no memory check is done when this happens, so be aware of memory consumption
        save_tRange : range of time indexes to be saved [start_idx, end_idx, step_idx], relative to self.imgRange
                 if specified: averaged intensity and autocorrelation will be computed for all images in self.imgRange
                 however, only reference times in save_tRange will be used to compute correlation maps
                 if None, self.imgRange will be used. end_idx is limited to the number of images in self.imgRange
                 Using save_tRange instead of self.imgRange allows computing correlation maps on 'valid' image pairs,
                 without restricting both time points to be within the specified range
        save_autocorr: if True, save autocorrelation (d0) map
        trim_endNaNs: if False, all correlation maps will have the same shape, set by save_tRange (if specified) or self.imgRange
                 and reported in the output *.ini file
                 if True, only valid correlation points will be saved: NaN maps resulting from
                 missing one of the two correlated images will not be saved. In this case, the shape reported in the *.ini
                 file will overestimate that of the saved correlation maps, which will depend on the time delay
                 (set this to True to optimize disk space)
        write_chunk: number of frames computed and written to disk at a time. It only affects memory usage
                 (and, marginally, speed), not the results

        Coarse-grained correlation maps (see CoarseGrain()) are computed from the images: the source correlation maps
        are computed in a temporary folder (with save_autocorr and write_chunk), and coarse-grained in self.outFolder
        (maps coarse-grained more than once: all the coarse-graining steps are done again).
        save_tRange and trim_endNaNs cannot be used with coarse-grained maps (ValueError)

        Returns
        -------
        res_4D : list of correlation maps (np.float32), if return_maps==True
        """
        if self.coarseGrain is not None:
            return self._ComputeCoarseGrained(silent=silent, return_maps=return_maps, save_tRange=save_tRange,
                                              save_autocorr=save_autocorr, trim_endNaNs=trim_endNaNs, write_chunk=write_chunk)
        log_params = {'lags': self.lagList, 'img_range': self.imgRange, 'crop_roi': self.cropROI, 'kernel': str(self.Kernel)}
        with sf.LogAnalysisStep(self.outFolder, 'CorrMaps.Compute', log_params):
            return self._Compute(silent=silent, return_maps=return_maps, save_tRange=save_tRange,
                                 save_autocorr=save_autocorr, trim_endNaNs=trim_endNaNs, write_chunk=write_chunk)

    def _Compute(self, silent=True, return_maps=False, save_tRange=None, save_autocorr=True, trim_endNaNs=False, write_chunk=100):
        """Computes correlation maps from the images: see Compute()"""
        strMsg = 'Computing correlation maps '
        if save_tRange is None:
            strMsg += 'on whole input range'
        else:
            strMsg += 'on subset of input range'
        # copy: the list given is not modified
        save_tRange = sf.ValidateRange(None if save_tRange is None else list(save_tRange), MaxVal=self.imgNumber, MinVal=0, replaceNone=True)
        # there are no reference times beyond the images of self.imgRange
        save_tRange[1] = min(int(save_tRange[1]), self.imgNumber)
        save_tList = list(range(*save_tRange))
        cmap_shape = [len(save_tList), self.outputShape[1], self.outputShape[2]]
        strMsg += ': ' + str(save_tRange) + '. Result will have shape ' + str(cmap_shape)
        sf.CheckCreateFolder(self.outFolder)
        self.ExportConfiguration(cmapcalc_params={'save_tRange': save_tRange, 'save_autocorr': save_autocorr, 'trim_endNaNs': trim_endNaNs, 'corrmap_shape': cmap_shape})
        write_chunk = max(1, int(write_chunk))
        if not silent:
            start_time = time.time()
            print(strMsg + '\nOutput folder: ' + self.outFolder)
        if not silent:
            print(' STEP 1: Loading images and computing average intensity...')

        # Pixel type of the input file (np.uint8 for 'B', np.uint16 for 'H', np.float32 for 'f', ...).
        # MIstack objects may not have DataType(): in that case fall back to float64
        in_dtype = np.dtype(self.MIinput.DataType()) if hasattr(self.MIinput, 'DataType') else np.dtype(np.float64)
        # Type of the big arrays kept in memory (AvgIntensity, AutoCorr): float32 is enough for integers
        # up to 16 bit and for float32 data, anything wider goes to float64.
        # All calculations on single frames are always done in float64 (temporary arrays, negligible memory):
        # this keeps the results close to the all-float64 original even where the local contrast is very low
        store_dtype = np.float32 if (in_dtype.itemsize <= 2 or in_dtype == np.float32) else np.float64

        # This will contain image data, eventually zero-padded, in the native type of the input file
        Intensity = np.empty(self.inputShape, dtype=in_dtype)
        # This will contain kernel-averaged intensity data
        AvgIntensity = np.empty([self.inputShape[0], self.outputShape[1], self.outputShape[2]], dtype=store_dtype)
        # This will contain autocorrelation data ("d0")
        AutoCorr = np.empty(self.outputShape, dtype=store_dtype)
        # Images are convolved with the kernel with Kernel.Convolve() (separable kernels: two 1D passes),
        # which returns float64 arrays
        # This is to properly normalize correlations at the edges
        ConvNorm = self.Kernel.Convolve(np.ones(self.inputShape[1:]))

        # Now load all images we need
        self.MIinput.OpenForReading()
        for utidx in range(len(self.UniqueIdx)):
            Intensity[utidx] = self.MIinput.GetImage(img_idx=self.UniqueIdx[utidx], cropROI=self.cropROI)
            tmp = self.Kernel.Convolve(Intensity[utidx].astype(np.float64))
            if (self.Kernel.convolveMode=='same'):
                tmp /= ConvNorm
            AvgIntensity[utidx] = tmp
        self.MIinput.Close()

        if not silent:
            print(' STEP 2: Computing contrast...')
        for tidx in range(self.outputShape[0]):
            # dtype=np.float64 makes numpy cast to float BEFORE squaring (squaring a uint8 array would overflow)
            tmp = self.Kernel.Convolve(np.square(Intensity[self.imgIdx[tidx,0,0]], dtype=np.float64))
            if (self.Kernel.Padding):
                tmp /= ConvNorm
            tmp /= np.square(AvgIntensity[tidx], dtype=np.float64)
            tmp -= 1
            AutoCorr[tidx] = tmp
        if save_autocorr:
            # OpenForWriting() opens (and truncates) the file; WriteData(closeAfter=False) then appends to it
            mi_d0 = MI.MIfile(_corrmap_fname(self.outFolder, 0), self.outMetaData)
            mi_d0.OpenForWriting()
            try:
                for first_t in range(0, self.outputShape[0], write_chunk):
                    mi_d0.WriteData(AutoCorr[first_t:first_t+write_chunk], closeAfter=False)
            finally:
                mi_d0.Close()

        if not silent:
            print(' STEP 3: Computing correlations...')
        if return_maps:
            res_4D = [np.asarray(AutoCorr, dtype=np.float32)]
        # Buffer for one chunk of correlation maps. It is allocated once and reused for all lags
        # (the output files are float32 anyway)
        CorrBuf = np.empty([min(write_chunk, max(cmap_shape[0], 1)), cmap_shape[1], cmap_shape[2]], dtype=np.float32)
        for lidx in range(self.numLags):
            cur_numtimes = cmap_shape[0]
            if trim_endNaNs:
                # reference times whose image t+tau exists (index >= 0 in self.imgIdx). They are the first ones:
                # the maps of the following times would be NaN
                cur_numtimes = int(np.count_nonzero(self.imgIdx[save_tList, lidx, 1] >= 0))
            if not silent:
                print(' ...lag ' + str(self.lagList[lidx]) + ' will have shape ' + str((cur_numtimes, cmap_shape[1], cmap_shape[2])))
            if return_maps:
                CorrMap = np.empty([cur_numtimes, cmap_shape[1], cmap_shape[2]], dtype=np.float32)
            mi_lag = MI.MIfile(_corrmap_fname(self.outFolder, self.lagList[lidx]), self.outMetaData)
            mi_lag.OpenForWriting()
            try:
                for first_t in range(0, cur_numtimes, write_chunk):
                    num_t = min(write_chunk, cur_numtimes - first_t)
                    for k in range(num_t):
                        # tidx: position in save_tList; t_ref: position of the reference image in self.imgRange.
                        # i1, i2: positions of image t and t+tau in Intensity/AvgIntensity (i.e. in self.UniqueIdx).
                        # Since the first self.imgNumber elements of UniqueIdx are the reference images, i1 == t_ref
                        tidx = first_t + k
                        t_ref = save_tList[tidx]
                        i1, i2 = self.imgIdx[t_ref, lidx]
                        if i2 < 0:
                            # t+tau is beyond the last image: no correlation can be computed
                            # (index -1 must not be used as a Python index, it would pick the last image)
                            CorrBuf[k] = np.nan
                        else:
                            tmp = self.Kernel.Convolve(np.multiply(Intensity[i1], Intensity[i2], dtype=np.float64))
                            if (self.Kernel.Padding):
                                tmp /= ConvNorm
                            tmp /= np.multiply(AvgIntensity[i1], AvgIntensity[i2], dtype=np.float64)
                            tmp -= 1
                            # NOTE: in principle a better normalization for CorrMap is with
                            # 0.5 * (AutoCorr[t] + AutoCorr[t+tau])
                            tmp /= AutoCorr[t_ref]
                            CorrBuf[k] = tmp
                    mi_lag.WriteData(CorrBuf[:num_t], closeAfter=False)
                    if return_maps:
                        CorrMap[first_t:first_t+num_t] = CorrBuf[:num_t]
            finally:
                mi_lag.Close()
            if return_maps:
                res_4D.append(CorrMap)

        if not silent:
            print('Procedure completed in {0:.1f} seconds!'.format(time.time()-start_time))
        if return_maps:
            return res_4D
        else:
            return None

    def CoarseGrain(self, out_folder, bin_x=1, bin_y=None, bin_t=1, bin_tau=None, t_range=None, crop_roi=None,
                    keep_original=True, n_threads=None, max_ram_gb=16.0):
        """Coarse-grains the correlation maps (with MIstack.CoarseGrain()): averages on bin_y x bin_x pixels,
        bin_t frames and bin_tau lags

        The coarse-grained maps form a normal correlation map folder (CorrMap_d*.dat and CorrMapsConfig.ini, which records
        the coarse-graining in the section [coarsegrain_parameters]), which can be used as input of RateMaps or RatioMaps.
        Their frames are imgRange[2] x bin_t x t_range[2] images apart, their pixels bin_x times larger.
        The maps of lag 0 (d0) are never averaged with other lags. Lag times of maps averaged on bin_tau lags are the
        (rounded) average of these lags, in images.
        Coarse-grained maps can be coarse-grained again: their configuration then also records the coarse-graining of
        their source maps (source_coarse_grain), so that the pixel size, the frame centers and Compute() account
        for all the coarse-graining steps.

        Parameters
        ----------
        out_folder : folder of the coarse-grained maps (must be another folder than self.outFolder)
        bin_x, bin_y : number of pixels averaged along x (columns) and y (rows). bin_y=None: bin_y=bin_x.
                       Pixels beyond the last complete bin are discarded
        bin_t : number of consecutive frames averaged (the last incomplete bin is discarded)
        bin_tau : number of consecutive lags averaged (None: 1). The last incomplete group is discarded
        t_range : frames of the correlation maps to coarse-grain [start, stop, step]. None: all
        crop_roi : region of the correlation maps to coarse-grain [topleftx, toplefty, width, height]. None: all
        keep_original : if False, the correlation maps of self.outFolder (CorrMap_d*.dat) are deleted once the
                        coarse-grained maps are written (their configuration is kept), and the deletion is written in
                        the analysis logs of both folders
        n_threads, max_ram_gb : see MIstack.CoarseGrain()

        Returns
        -------
        CorrMaps object of the coarse-grained maps
        """
        if os.path.normcase(os.path.abspath(out_folder)) == os.path.normcase(os.path.abspath(self.outFolder)):
            raise ValueError('CorrMaps.CoarseGrain(): out_folder must be another folder than the one of the correlation maps ({0})'.format(self.outFolder))
        log_params = {'bin_x': bin_x, 'bin_y': bin_y, 'bin_t': bin_t, 'bin_tau': bin_tau, 't_range': t_range, 'crop_roi': crop_roi,
                      'keep_original': keep_original, 'source': self.outFolder}
        with sf.LogAnalysisStep(out_folder, 'CorrMaps.CoarseGrain', log_params) as log_step:
            res = self._CoarseGrain(out_folder, bin_x, bin_y, bin_t, bin_tau, t_range, crop_roi, n_threads, max_ram_gb)
            if not keep_original:
                deleted = [mi.FileName for mi in self.GetCorrMaps(openMIfiles=False).MIfiles if mi is not None]
                self.CloseMaps()
                for fname in deleted:
                    os.remove(fname)
                msg = '{0} correlation map files of {1} deleted (keep_original=False)'.format(len(deleted), self.outFolder)
                log_step.Note(msg)
                sf.WriteAnalysisLog(self.outFolder, 'CorrMaps.CoarseGrain', 'note', msg + ', after coarse-graining them in ' + str(out_folder))
        return res

    def _CoarseGrain(self, out_folder, bin_x=1, bin_y=None, bin_t=1, bin_tau=None, t_range=None, crop_roi=None,
                     n_threads=None, max_ram_gb=16.0, source_folder=None, lag_list=None, source_lags=None):
        """Coarse-grains the correlation maps in out_folder (see CoarseGrain()). Returns the CorrMaps object of the
        coarse-grained maps, whose configuration records source_folder (default: self.outFolder) as the source folder
        and source_lags (default: self.lagList) as the lags of the source maps.
        lag_list : None (all the nonzero lags of the maps in self.outFolder), or the nonzero lags to be coarse-grained"""
        stack = self.GetCorrMaps()
        lags = [int(l) for l in stack.IdxList if l != 0 and (lag_list is None or int(l) in lag_list)]
        if len(lags) == 0:
            raise IOError('CorrMaps.CoarseGrain(): no correlation maps with nonzero lag in ' + str(self.outFolder))
        t_range = [int(v) for v in MI.Validate_zRange(t_range, stack.ImgsPerMIfile)]
        crop_roi = [int(v) for v in MI.ValidateROI(None if crop_roi is None else list(crop_roi), stack.ImageShape(), replaceNone=True)]
        sf.CheckCreateFolder(out_folder)
        cg_kw = dict(bin_x=bin_x, bin_y=bin_y, bin_t=bin_t, zRange=t_range, cropROI=crop_roi, open_files=False,
                     n_threads=n_threads, max_ram_gb=max_ram_gb)
        with tempfile.TemporaryDirectory(dir=out_folder, prefix='cg_tmp_') as tmp_dir:
            # lag 0 (d0) on its own: it is never averaged with other lags
            parts = [([0], 1, os.path.join(tmp_dir, 'd0'))] if 0 in stack.IdxList else []
            parts.append((lags, bin_tau, os.path.join(tmp_dir, 'lags')))
            cg_lags = []
            for idx_list, cur_bin_tau, part_folder in parts:
                stack.CoarseGrain(bin_tau=cur_bin_tau, out_path=part_folder, out_prefix='cg_', idx_list=idx_list, **cg_kw)
                part_meta = cf.Config(os.path.join(part_folder, 'cg_metadata.ini'))
                cg_info = {key: part_meta.Get('CoarseGrain', key) for key in part_meta.ToDict(section='CoarseGrain')}
                cg_meta = {key: part_meta.Get('MIfile', key) for key in part_meta.ToDict(section='MIfile')}
                # file names of MIstack.CoarseGrain(): prefix + lag zero-padded to the digits of the largest lag
                width = len(str(max(cg_info['idx_out'])))
                for idx_out in cg_info['idx_out']:
                    os.replace(os.path.join(part_folder, 'cg_' + str(int(idx_out)).zfill(width) + '.dat'),
                               _corrmap_fname(out_folder, idx_out))
                    if idx_out != 0:
                        cg_lags.append(int(idx_out))
                if idx_list != [0]:
                    lag_info = cg_info
        # Coarse-grained maps: frames imgRange[2] * t_range[2] * bin_t images apart
        n_frames, (y_bins, x_bins) = int(cg_meta['shape'][0]), (int(lag_info['bin_y']), int(lag_info['bin_x']))
        cg_step = int(self.imgRange[2]) * t_range[2] * int(lag_info['bin_t'])
        first_img = int(self.imgRange[0]) + t_range[0] * int(self.imgRange[2])
        # center of the frames of the source maps, relative to their image: not 0 if they are coarse-grained in time
        src_offset = 0.0
        if self.coarseGrain is not None and len(self.coarseGrain['frame_centers']) > 0:
            src_offset = float(self.coarseGrain['frame_centers'][0]) - int(self.imgRange[0])
        coarse_grain = {'bin_x': x_bins, 'bin_y': y_bins, 'bin_t': int(lag_info['bin_t']), 'bin_tau': int(lag_info['bin_tau']),
                        't_range': t_range, 'crop_roi': crop_roi,
                        'source_folder': os.path.abspath(self.outFolder if source_folder is None else source_folder),
                        'source_lags': list(self.lagList if source_lags is None else source_lags),
                        'source_img_range': list(self.imgRange),
                        'source_lags_used': [int(l) for l in lag_info['idx_used']],
                        # image index at the center of every frame (the frames start at the images of img_range)
                        'frame_centers': [src_offset + first_img + (j + (int(lag_info['bin_t']) - 1) / (2.0 * int(lag_info['bin_t']))) * cg_step
                                          for j in range(n_frames)]}
        if self.coarseGrain is not None:
            # maps coarse-grained again: the coarse-graining of their source maps, for the pixel size and for Compute()
            coarse_grain['source_coarse_grain'] = dict(self.coarseGrain)
        img_stop = min(first_img + n_frames * cg_step, int(self.MIinput.ImageNumber()))
        res = CorrMaps(self.MIinput, out_folder, sorted(cg_lags), self.Kernel, [first_img, img_stop, cg_step],
                       self.cropROI, coarse_grain=coarse_grain)
        res.ExportConfiguration()
        return res

    def _ComputeCoarseGrained(self, silent=True, return_maps=False, save_tRange=None, save_autocorr=True, trim_endNaNs=False,
                              write_chunk=100):
        """Computes coarse-grained correlation maps from the images (see Compute()), through a temporary folder:
        the source maps are computed there (if they are coarse-grained too, by their own _ComputeCoarseGrained()),
        then coarse-grained in self.outFolder"""
        cg = self.coarseGrain
        if save_tRange is not None:
            raise ValueError('CorrMaps.Compute(): save_tRange cannot be used with coarse-grained maps (their t_range is ' + str(cg['t_range']) + ')')
        if trim_endNaNs:
            raise ValueError('CorrMaps.Compute(): trim_endNaNs cannot be used with coarse-grained maps (they are computed from source maps with all their frames)')
        # lags of the source maps that were coarse-grained (source_lags may have more, or fewer: the lags of the files
        # found in the source folder were used)
        lags_used = [int(l) for l in cg.get('source_lags_used', cg['source_lags'])]
        sf.CheckCreateFolder(self.outFolder)
        with sf.LogAnalysisStep(self.outFolder, 'CorrMaps.Compute', {'coarse_grained': True, 'source_lags': lags_used,
                                                                     'source_img_range': cg['source_img_range']}):
            self.CloseMaps()
            with tempfile.TemporaryDirectory(dir=self.outFolder, prefix='src_tmp_') as tmp_dir:
                source = CorrMaps(self.MIinput, tmp_dir, lags_used, self.Kernel, list(cg['source_img_range']), self.cropROI,
                                  coarse_grain=cg.get('source_coarse_grain', None))
                # The source maps are closed also if there is an error: on Windows, the temporary folder cannot be
                # removed while they are open, and that error would replace this one
                try:
                    if source.coarseGrain is None:
                        source._Compute(silent=silent, save_autocorr=save_autocorr, write_chunk=write_chunk)
                    else:
                        source._ComputeCoarseGrained(silent=silent, save_autocorr=save_autocorr, write_chunk=write_chunk)
                    source._CoarseGrain(self.outFolder, bin_x=int(cg['bin_x']), bin_y=int(cg['bin_y']), bin_t=int(cg['bin_t']),
                                        bin_tau=int(cg['bin_tau']), t_range=list(cg['t_range']), crop_roi=list(cg['crop_roi']),
                                        source_folder=cg['source_folder'], lag_list=lags_used, source_lags=cg['source_lags'])
                finally:
                    source.CloseMaps()
        if return_maps:
            return [np.asarray(m, dtype=np.float32) for m in self.ReadAllCorrMaps()]
        return None

    def GetCorrMaps(self, openMIfiles=True):
        """Searches for MIfile correlation maps

        Parameters
        ----------
        openMIfiles: if true, it opens all MIfiles for reading.

        Returns
        -------
        MIstack of the correlation maps in self.outFolder, one MIfile per lag (lag 0: d0, the contrast).
        It is loaded once and kept by this object, until CloseMaps() closes its files
        """

        if (self.cmapStack is None):
            self.cmapStack = self._LoadCorrMaps(openMIfiles)

        return self.cmapStack

    def _LoadCorrMaps(self, openMIfiles=True):
        """New MIstack of the correlation maps in self.outFolder (see GetCorrMaps()), not kept by this object:
        its files are closed by the caller (MIstack.CloseAll())"""
        return MIs.LoadFolder(self.outFolder, config_fname=os.path.join(self.outFolder, 'CorrMapsConfig.ini'),\
                              config_section='corrmap_metadata', mi_prefix='CorrMap_d', mi_ext='.dat', mi_sort='ASC', open_mifiles=openMIfiles)

    def ReadAllCorrMaps(self, zRange=None, cropROI=None):
        return self.GetCorrMaps(openMIfiles=True).ReadAll(zRange=zRange, cropROI=cropROI)
    
    def CloseMaps(self):
        if (self.cmapStack is not None):
            self.cmapStack.CloseAll()
            self.cmapStack = None
    
    def GetCorrMapsNumber(self):
        assert (self.cmapStack is not None), 'Correlation maps not loaded yet'
        return self.cmapStack.Count()
    
    def GetCorrTimetrace(self, pxLocs, zRange=None, lagList=None, excludeLags=[], lagFlip=False, returnCoords=False,\
                         squeezeResult=True, readConsecutive=1, skipGet=False):
        if not skipGet:
            self.GetCorrMaps()
        return self.cmapStack.GetTimetrace(pxLocs, zRange=zRange, idx_list=lagList, excludeIdxs=excludeLags, returnCoords=returnCoords,\
                         squeezeResult=squeezeResult, readConsecutive=readConsecutive, lagFlip=lagFlip, zStep=self.imgRange[2])
        
    def GetCorrValues(self, pxLocs, tList, lagList, lagFlip=False, do_squeeze=True, readConsecutive=1, skipGet=False):
        if not skipGet:
            self.GetCorrMaps()
        return self.cmapStack.GetValues(pxLocs, tList, idx_list=lagList, do_squeeze=do_squeeze, readConsecutive=readConsecutive, lagFlip=lagFlip, zStep=self.imgRange[2])
