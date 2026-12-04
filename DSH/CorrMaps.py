import os
import logging
import numpy as np
import time
from scipy import signal
from DSH import Kernel as DSHker
from DSH import Config as cf
from DSH import MIfile as MI
from DSH import MIstack as MIs
from DSH import SharedFunctions as sf

logger = logging.getLogger(__name__)

# Section of the configuration of coarse-grained correlation maps (CoarseGrainedCorrMaps.ExportConfiguration())
# that tells where they are. LoadFromConfig() loads a CoarseGrainedCorrMaps if a configuration file has it
COARSEGRAIN_SECTION = 'coarsegrained_maps'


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
    a CorrMaps object with an "empty" image MIfile (containing metadata but no actual image data)
    if the configuration describes coarse-grained correlation maps (section [coarsegrained_maps], written by
    CoarseGrainedCorrMaps.ExportConfiguration()), a CoarseGrainedCorrMaps object. Relative paths in that
    section are relative to outFolder
    """
    config = cf.Config(ConfigFile)
    if (outFolder is None):
        outFolder = config.Get('corrmap_parameters', 'out_folder')
    if config.HasSection(COARSEGRAIN_SECTION):
        return _LoadCoarseGrainedFromConfig(config, outFolder)
    kernel_specs = DSHker.Kernel(config.ToDict(section='kernel'))
    return CorrMaps(MI.MIfile(None,config.ToDict(section='imgs_metadata')),\
                            outFolder, config.Get('corrmap_parameters', 'lags', [], int),\
                            kernel_specs, config.Get('corrmap_parameters', 'img_range', None, int),\
                            config.Get('corrmap_parameters', 'crop_roi', None, int))


def LoadCoarseGrained(cg_path, outFolder=None, corrmaps_config=None, img_step=None,
                      metadata_fname=None, mi_prefix='cg_', mi_ext='.dat'):
    """Loads correlation maps coarse-grained with MIstack.CoarseGrain(), to be read like CorrMaps
    and used as input of RateMaps

    Example: correlation maps of a CorrMaps object cm, coarse-grained into one file:
        cm.GetCorrMaps().CoarseGrain(bin_x=4, bin_t=10, out_path='cg/cmaps.dat', merge=True)
        cg_maps = LoadCoarseGrained('cg/cmaps.dat')
        rate_maps = RateMaps.RateMaps(cg_maps, ...)

    Parameters: see CoarseGrainedCorrMaps

    Returns
    -------
    CoarseGrainedCorrMaps object
    """
    return CoarseGrainedCorrMaps(cg_path, outFolder=outFolder, corrmaps_config=corrmaps_config, img_step=img_step,
                                 metadata_fname=metadata_fname, mi_prefix=mi_prefix, mi_ext=mi_ext)


def _path_for_config(path, folder):
    """path relative to folder if it is inside it (so that the two can be moved together), absolute otherwise"""
    path = os.path.abspath(path)
    try:
        rel_path = os.path.relpath(path, os.path.abspath(folder))
    except ValueError:
        # Windows: path and folder on different drives
        return path
    if rel_path == os.pardir or rel_path.startswith(os.pardir + os.sep):
        return path
    return rel_path


def _same_path(path1, path2):
    return os.path.normcase(os.path.abspath(path1)) == os.path.normcase(os.path.abspath(path2))


def _LoadCoarseGrainedFromConfig(config, outFolder):
    """Restores the CoarseGrainedCorrMaps described by a configuration (Config object) written by
    CoarseGrainedCorrMaps.ExportConfiguration(). Relative paths are relative to outFolder"""
    def _get_path(key):
        return sf.GetAbsolutePath(config.Get(COARSEGRAIN_SECTION, key, None, str), root_path=outFolder)
    res = CoarseGrainedCorrMaps(_get_path('cg_path'), outFolder=outFolder, metadata_fname=_get_path('metadata_file'),
                                img_step=config.Get(COARSEGRAIN_SECTION, 'img_step', 1, int),
                                # StrParse() reads an empty string as None
                                mi_prefix=config.Get(COARSEGRAIN_SECTION, 'mi_prefix', '', str) or '',
                                mi_ext=config.Get(COARSEGRAIN_SECTION, 'mi_ext', '', str) or '')
    # Information on the source correlation maps, which may not be available any more
    res.imgRange = config.Get('corrmap_parameters', 'img_range', res.imgRange, int)
    res.cropROI = config.Get('corrmap_parameters', 'crop_roi', res.cropROI, int)
    if config.HasSection('kernel'):
        res.Kernel = DSHker.Kernel(config.ToDict(section='kernel'))
    if config.HasSection('imgs_metadata'):
        res.imgsMetadata = config.ToDict(section='imgs_metadata')
    return res


class CorrMaps():
    """ Class to compute correlation maps from a MIfile """
    
    def __init__(self, MIin, outFolder, lagList, convKernel, imgRange=None, cropROI=None):
        """Initialize CorrMaps
        
        Parameters
        ----------
        MIin       : input multi image file (MIfile class) or stack of files (MIstack class)
                     both inputs can be used equivalently. If a stack is given, it will be considered
                     as a 't' type stack
        outFolder  : output folder path. If the directory doesn't exist, it will be created
        lagList    : list of lagtimes (in image units, regardless the step specified in imgRange)
        convKernel : DSH.Kernel object 
        imgRange   : range of images to be analyzed [start_idx, end_idx, step_idx]
                     if None, all images will be analyzed
        cropROI    : ROI to be analyzed: [topleftx, toplefty, width, height]
                     if None, full images will be analyzed
        """
        self.MIinput = MIin
        self.outFolder = outFolder
        self.lagList = lagList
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
        self.outMetaData = {
                'hdr_len' : 0,
                'shape' : self.outputShape,
                'px_format' : 'f',
                'fps' : self.MIinput.GetFPS()*1.0/self.imgRange[2],
                'px_size' : self.MIinput.GetPixelSize()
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
        # Now let's populate it with eventual t2 image indexes that are not already in there:
        for tidx in range(self.imgNumber):
            cur_t1 = t1_list[tidx]
            for lidx in range(self.numLags):
                self.imgIdx[tidx, lidx, 0] = tidx
                cur_t2 = cur_t1 + self.lagList[lidx]
                if cur_t2 < self.MIinput.ImageNumber():
                    if cur_t2 not in self.UniqueIdx:
                        self.UniqueIdx.append(cur_t2)
                    self.imgIdx[tidx, lidx, 1] = self.UniqueIdx.index(cur_t2)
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
        if cmapcalc_params is not None:
            dict_to_exp['cmapcalc_parameters'] = cmapcalc_params
        return dict_to_exp

    def ExportConfiguration(self, cmapcalc_params=None):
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
                 if None, self.imgRange will be used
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

        Returns
        -------
        res_4D : list of correlation maps (np.float32), if return_maps==True
        """
        strMsg = 'Computing correlation maps '
        if save_tRange is None:
            strMsg += 'on whole input range:'
        else:
            strMsg += 'on subset of input range:'
        save_tRange = sf.ValidateRange(save_tRange, MaxVal=self.imgNumber, MinVal=0, replaceNone=True)
        save_tList = list(range(*save_tRange))
        cmap_shape = [len(save_tList), self.outputShape[1], self.outputShape[2]]
        strMsg += ': ' + str(save_tRange) + '. Result will have shape ' + str(cmap_shape)
        sf.CheckCreateFolder(self.outFolder)
        self.ExportConfiguration(cmapcalc_params={'save_tRange': save_tRange, 'save_autocorr': save_autocorr, 'trim_endNaNs': trim_endNaNs, 'corrmap_shape': cmap_shape})
        write_chunk = max(1, int(write_chunk))
        if not silent:
            start_time = time.time()
            print(strMsg + '\nOutput folder: ' + self.outFolder + '\nNew function (updated 04/12/26)')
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
        # 2D Kernel to convolve to spatially average images
        ker2D = self.Kernel.ToMatrix()
        # This is to properly normalize correlations at the edges
        ConvNorm = signal.convolve2d(np.ones(self.inputShape[1:]), ker2D, mode=self.Kernel.convolveMode, **self.Kernel.convolve_kwargs)

        # Now load all images we need
        self.MIinput.OpenForReading()
        for utidx in range(len(self.UniqueIdx)):
            Intensity[utidx] = self.MIinput.GetImage(img_idx=self.UniqueIdx[utidx], cropROI=self.cropROI)
            tmp = signal.convolve2d(Intensity[utidx].astype(np.float64), ker2D, mode=self.Kernel.convolveMode, **self.Kernel.convolve_kwargs)
            if (self.Kernel.convolveMode=='same'):
                tmp = np.true_divide(tmp, ConvNorm)
            AvgIntensity[utidx] = tmp
        self.MIinput.Close()

        if not silent:
            print(' STEP 2: Computing contrast...')
        for tidx in range(self.outputShape[0]):
            # dtype=np.float64 makes numpy cast to float BEFORE squaring (squaring a uint8 array would overflow)
            tmp = signal.convolve2d(np.square(Intensity[self.imgIdx[tidx,0,0]], dtype=np.float64),\
                                    ker2D, mode=self.Kernel.convolveMode, **self.Kernel.convolve_kwargs)
            if (self.Kernel.Padding):
                tmp = np.true_divide(tmp, ConvNorm)
            AutoCorr[tidx] = np.subtract(np.true_divide(tmp, np.square(AvgIntensity[tidx], dtype=np.float64)),1)
        if save_autocorr:
            # OpenForWriting() opens (and truncates) the file; WriteData(closeAfter=False) then appends to it
            mi_d0 = MI.MIfile(os.path.join(self.outFolder, 'CorrMap_d0.dat'), self.outMetaData)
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
                cur_numtimes = max(0, min(cur_numtimes, self.imgNumber-self.lagList[lidx]-save_tRange[0]))
            if not silent:
                print(' ...lag ' + str(self.lagList[lidx]) + ' will have shape ' + str((cur_numtimes, cmap_shape[1], cmap_shape[2])))
            if return_maps:
                CorrMap = np.empty([cur_numtimes, cmap_shape[1], cmap_shape[2]], dtype=np.float32)
            mi_lag = MI.MIfile(os.path.join(self.outFolder, 'CorrMap_d' + str(self.lagList[lidx]).zfill(4) + '.dat'), self.outMetaData)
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
                            tmp = signal.convolve2d(np.multiply(Intensity[i1], Intensity[i2], dtype=np.float64),\
                                                    ker2D, mode=self.Kernel.convolveMode, **self.Kernel.convolve_kwargs)
                            if (self.Kernel.Padding):
                                tmp = np.true_divide(tmp, ConvNorm)
                            CorrBuf[k] = np.true_divide(np.subtract(np.true_divide(tmp,\
                                                                                   np.multiply(AvgIntensity[i1], AvgIntensity[i2], dtype=np.float64)),\
                                                                    1),\
                                                        AutoCorr[t_ref])
                            # NOTE: in principle a better normalization for CorrMap is with
                            # 0.5 * (AutoCorr[t] + AutoCorr[t+tau])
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
    
    def GetCorrMaps(self, openMIfiles=True):
        """Searches for MIfile correlation maps
        
        Parameters
        ----------
        openMIfiles: if true, it opens all MIfiles for reading.
        getAutocorr: if True, returns d0 in the list of correlation maps
                    otherwise, returns None instead of the autocorrelation map
        
        Returns
        -------
        corr_config: configuration file for correlation maps
        corr_mifiles: list of correlation maps, one per time delay
        lag_list: list of lagtimes
        """
        
        if (self.cmapStack is None):
            self.cmapStack = MIs.LoadFolder(self.outFolder, config_fname=os.path.join(self.outFolder, 'CorrMapsConfig.ini'),\
                                                config_section='corrmap_metadata', mi_prefix='CorrMap_d', mi_ext='.dat', mi_sort='ASC', open_mifiles=openMIfiles)
    
        return self.cmapStack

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


class CoarseGrainedCorrMaps(CorrMaps):
    """Correlation maps coarse-grained with MIstack.CoarseGrain()

    They are read like the maps of CorrMaps (GetCorrMaps(), GetCorrTimetrace(), GetCorrValues(), ReadAllCorrMaps())
    and can be used as input of RateMaps, but they cannot be computed (Compute()).
    Lag indexes are still time delays in images. Frames are imgRange[2] images apart: the image step of the
    source correlation maps (img_step) x bin_t x the step of the zRange of the coarse-graining. RateMaps uses it
    to convert time delays into seconds, and writes its output in outFolder.
    MIinput is None (there are no input images); the image metadata of the source maps, if known, are in imgsMetadata
    """

    def __init__(self, cg_path, outFolder=None, corrmaps_config=None, img_step=None,
                 metadata_fname=None, mi_prefix='cg_', mi_ext='.dat'):
        """Initialize CoarseGrainedCorrMaps

        Parameters
        ----------
        cg_path :    output of MIstack.CoarseGrain(): with merge=True, the merged binary file,
                     with merge=False, the folder with one MIfile per lag time.
                     Merged files written by MIstack.Export(merge=True) can also be read (as not binned)
        outFolder :  output folder (for RateMaps). If None, the folder of the coarse-grained maps.
                     It cannot hold the configuration (CorrMapsConfig.ini) of other correlation maps,
                     whose rate maps would be overwritten (ValueError)
        corrmaps_config : CorrMapsConfig.ini of the correlation maps that were coarse-grained.
                     It gives their image step (imgRange[2] of CorrMaps), kernel and image metadata.
                     If None, CorrMapsConfig.ini in the source_folder recorded by MIstack.CoarseGrain(), if any
                     (files coarse-grained before source_folder was recorded have none)
        img_step :   image step of the correlation maps that were coarse-grained (imgRange[2] of CorrMaps),
                     if corrmaps_config is not available. If None, read from corrmaps_config;
                     if there is none, 1, with a warning: rates are wrong if the maps were computed every few images
        metadata_fname : metadata of the coarse-grained maps. If None, the name used by MIstack.CoarseGrain():
                     <cg_path without extension>_metadata.ini for a merged file, <mi_prefix>metadata.ini in the folder
        mi_prefix, mi_ext : prefix and extension of the MIfiles in the folder (merge=False),
                     defaults of MIstack.CoarseGrain()
        """
        # First: __del__() calls CloseMaps(), also if __init__ raises an exception
        self.cmapStack = None
        self.cgPath = os.path.abspath(cg_path)
        if os.path.isfile(self.cgPath):
            self.merged = True
            def_metadata = os.path.splitext(self.cgPath)[0] + '_metadata.ini'
            def_out_folder = os.path.dirname(self.cgPath)
        elif os.path.isdir(self.cgPath):
            self.merged = False
            def_metadata = os.path.join(self.cgPath, mi_prefix + 'metadata.ini')
            def_out_folder = self.cgPath
        else:
            raise IOError('Coarse-grained correlation maps ' + str(cg_path) + ' not found')
        self.cgMetadataFile = os.path.abspath(def_metadata if metadata_fname is None else metadata_fname)
        if not os.path.isfile(self.cgMetadataFile):
            raise IOError('Metadata file ' + str(self.cgMetadataFile) + ' of the coarse-grained correlation maps not found')
        self.miPrefix, self.miExt = mi_prefix, mi_ext
        cg_config = cf.Config(self.cgMetadataFile)

        # Shape of the maps of one lag time, and lag indexes
        if self.merged:
            stack_shape = cg_config.Get('MIfile', 'stack_shape', None, int)
            all_lags = cg_config.Get('MIfile', 'idx_list', None, int)
            if (stack_shape is None or all_lags is None):
                raise ValueError('{0} is not a merged file: the [MIfile] section of {1} has no stack_shape '
                                 'or idx_list'.format(cg_path, self.cgMetadataFile))
            map_shape = stack_shape[1:]
        else:
            map_shape = cg_config.Get('MIfile', 'shape', None, int)
            all_lags = [sf.LastIntInStr(fname) for fname in sf.FindFileNames(self.cgPath, Prefix=mi_prefix, Ext=mi_ext)]
            all_lags = [lag for lag in all_lags if lag is not None]
            if len(all_lags) == 0:
                raise IOError('No coarse-grained correlation maps ({0}*{1}) found in {2}'.format(mi_prefix, mi_ext, self.cgPath))
        self.lagList = [lag for lag in sorted(all_lags) if lag != 0]
        self.numLags = len(self.lagList)
        self.outMetaData = {'hdr_len' : 0,
                            'shape' : list(map_shape),
                            'px_format' : cg_config.Get('MIfile', 'px_format', 'f', str),
                            'fps' : cg_config.Get('MIfile', 'fps', 1.0, float),
                            'px_size' : cg_config.Get('MIfile', 'px_size', 1.0, float)}

        # Coarse-graining parameters (None if not available, e.g. for files merged by MIstack.Export())
        self.cgParams = {}
        for key, cast in [('bin_x', int), ('bin_y', int), ('bin_t', int), ('bin_tau', int), ('zRange', int), ('ROI', int),
                          ('idx_used', int), ('idx_out', int), ('frame_centers', float), ('source_folder', str)]:
            self.cgParams[key] = cg_config.Get('CoarseGrain', key, None, cast)
        bin_tau, idx_used = self.cgParams['bin_tau'], self.cgParams['idx_used']
        if (bin_tau is not None and bin_tau > 1 and idx_used is not None and 0 in idx_used):
            # idx_used is sorted: lag 0 is in the first group
            logger.warning('{0}: lag 0 (d0, which is the contrast, not a correlation) was averaged with lags {1} (bin_tau={2}), '
                           'so lag index {3} is not reliable. Exclude lag 0 when coarse-graining correlation maps with bin_tau>1: '
                           'MIstack.CoarseGrain(..., excludeIdxs=[0])'.format(cg_path, idx_used[1:bin_tau], bin_tau,
                                                                             (self.cgParams['idx_out'] or ['?'])[0]))

        # Source correlation maps (the ones that were coarse-grained)
        if (corrmaps_config is None and self.cgParams['source_folder'] is not None):
            src_config_fname = os.path.join(self.cgParams['source_folder'], 'CorrMapsConfig.ini')
            if os.path.isfile(src_config_fname):
                corrmaps_config = src_config_fname
                logger.debug('Configuration of the source correlation maps read from ' + str(src_config_fname))
        self.MIinput = None
        self.imgsMetadata = None
        self.Kernel = None
        self.cropROI = None
        src_start, src_step = 0, None
        if (corrmaps_config is not None):
            src_config = cf.Config(corrmaps_config)
            src_range = src_config.Get('corrmap_parameters', 'img_range', None, int)
            if src_range is not None:
                src_start, src_step = src_range[0], src_range[2]
            self.cropROI = src_config.Get('corrmap_parameters', 'crop_roi', None, int)
            if src_config.HasSection('kernel'):
                self.Kernel = DSHker.Kernel(src_config.ToDict(section='kernel'))
            if src_config.HasSection('imgs_metadata'):
                self.imgsMetadata = src_config.ToDict(section='imgs_metadata')
        if (img_step is not None):
            src_step = int(img_step)
        elif (src_step is None):
            logger.warning('{0}: image step of the correlation maps that were coarse-grained unknown, 1 assumed '
                           '(maps computed on every image). Otherwise time delays and rates are wrong: '
                           'pass corrmaps_config (their CorrMapsConfig.ini) or img_step'.format(cg_path))
            src_step = 1
        self.imgStep = src_step

        # Images analyzed, as imgRange of CorrMaps: [first image, last image + step, images between frames]
        bin_t = 1 if self.cgParams['bin_t'] is None else self.cgParams['bin_t']
        z_range = [0, 0, 1] if self.cgParams['zRange'] is None else self.cgParams['zRange']
        frame_step = self.imgStep * bin_t * z_range[2]
        img_start = src_start + self.imgStep * z_range[0]
        self.imgNumber = int(map_shape[0])
        self.imgRange = [img_start, img_start + self.imgNumber * frame_step, frame_step]

        self.outFolder = def_out_folder if outFolder is None else outFolder
        self._check_out_folder()
        sf.CheckCreateFolder(self.outFolder)

    def __repr__(self):
        return '<CoarseGrainedCorrMaps class>'

    def __str__(self):
        str_res  = CorrMaps.__str__(self)
        str_res += '\n| coarse-grained  : ' + str(self.cgPath)
        str_res += '\n| bin x,y,t,tau   : ' + str([self.cgParams[key] for key in ['bin_x', 'bin_y', 'bin_t', 'bin_tau']])
        str_res += '\n|-----------------+---------------'
        return str_res

    def _check_out_folder(self):
        """Raises ValueError if outFolder has the configuration (CorrMapsConfig.ini) of other correlation maps:
        rate maps computed from these maps would overwrite theirs, and RateMaps.ComputeMultiproc() would read them"""
        config_fname = os.path.join(self.outFolder, 'CorrMapsConfig.ini')
        if os.path.isfile(config_fname):
            other_path = cf.Config(config_fname).Get(COARSEGRAIN_SECTION, 'cg_path', None, str)
            if (other_path is None or not _same_path(sf.GetAbsolutePath(other_path, root_path=self.outFolder), self.cgPath)):
                raise ValueError('{0} has the configuration (CorrMapsConfig.ini) of other correlation maps: '
                                 'rate maps computed from {1} would overwrite theirs. '
                                 'Choose another outFolder'.format(self.outFolder, self.cgPath))

    def GetConfiguration(self, cmapcalc_params=None):
        """Configuration of the coarse-grained correlation maps, written by ExportConfiguration():
        LoadFromConfig() loads them back. Paths are relative to outFolder if they are inside it

        Returns
        -------
        dict of sections {section_name : dict of options}
        """
        res = {'corrmap_metadata' : dict(self.outMetaData),
               'corrmap_parameters' : {'out_folder' : os.path.abspath(self.outFolder),
                                       'lags' : self.lagList,
                                       'img_range' : self.imgRange,
                                       'crop_roi' : self.cropROI},
               COARSEGRAIN_SECTION : {'cg_path' : _path_for_config(self.cgPath, self.outFolder),
                                      'metadata_file' : _path_for_config(self.cgMetadataFile, self.outFolder),
                                      'mi_prefix' : self.miPrefix,
                                      'mi_ext' : self.miExt,
                                      'img_step' : self.imgStep}}
        if (self.Kernel is not None):
            res['kernel'] = self.Kernel.ToDict()
        if (self.imgsMetadata is not None):
            res['imgs_metadata'] = self.imgsMetadata
        if (cmapcalc_params is not None):
            res['cmapcalc_parameters'] = cmapcalc_params
        return res

    def Compute(self, *args, **kwargs):
        raise NotImplementedError('Coarse-grained correlation maps cannot be computed: compute correlation maps '
                                  'with CorrMaps.Compute(), then coarse-grain them with MIstack.CoarseGrain()')

    def GetCorrMaps(self, openMIfiles=True):
        """Loads the coarse-grained correlation maps (once) as a MIstack, with one MIfile per lag index
        (lag 0, d0, is there if it was coarse-grained too)

        Parameters
        ----------
        openMIfiles: if true, it opens all MIfiles for reading.

        Returns
        -------
        MIstack of the coarse-grained maps
        """
        if (self.cmapStack is None):
            if self.merged:
                self.cmapStack = MIs.MIstack(self.cgPath, MetaData=self.cgMetadataFile, MetaDataSection='MIfile',
                                             Load=True, OpenFiles=openMIfiles, StackType='tau')
            else:
                self.cmapStack = MIs.LoadFolder(self.cgPath, config_fname=self.cgMetadataFile, config_section='MIfile',
                                                mi_prefix=self.miPrefix, mi_ext=self.miExt, mi_sort='ASC', open_mifiles=openMIfiles)
        return self.cmapStack
