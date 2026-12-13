import os
import numpy as np
import collections
import logging
import tempfile

from DSH import Config as cf
from DSH import MIfile as MI
from DSH import SharedFunctions as sf

logger = logging.getLogger(__name__)

def LoadFolder(mi_folder, config_fname, config_section='MIfile', mi_prefix='', mi_ext='.dat', mi_sort='ASC', open_mifiles=True, stack_type='tau'):
    """Searches for MIfiles in a folder and loads them
        
    Parameters
    ----------
    mi_folder      : folder to search.
    config_fname   : full path of configuration filename
    config_section : title of the configuration section
    mi_prefix      : filter only files in folder whose filename begins with mi_prefix
    mi_ext         : filter only files in folder whose filename ends with mi_ext
    mi_sort        : sort filenames in ascending (ASC) or descending (DESC) order
    open_mifiles   : if True, open all MIfiles for reading
    stack_type     : {'tau','t'}, sets MIstack.StackType
    
    Returns
    -------
    conf_cmaps: configuration file for correlation maps
    cmap_mifiles: list of correlation maps, one per time delay
    all_lagtimes: list of lagtimes
    """
    assert os.path.isdir(mi_folder), 'MIfile folder ' + str(mi_folder) + ' not found.'
    assert os.path.isfile(config_fname), 'Configuration file ' + str(config_fname) + ' not found'
    all_mi_fnames = sf.FindFileNames(mi_folder, Prefix=mi_prefix, Ext=mi_ext, Sort=mi_sort, AppendFolder=True)
    mi_stack = MIstack(MIfiles=all_mi_fnames, MetaData=config_fname, MetaDataSection=config_section, Load=True, OpenFiles=open_mifiles, StackType=stack_type)
    return mi_stack


def _GetValuesDtype(mi_list):
    """dtype of the values returned by MIstack.GetValues() for the MIfiles in mi_list (None elements are ignored):
    float32 if all pixel values are exactly represented in float32 (px_format 'f', or integers of 8 or 16 bits,
    or bool), float64 otherwise (e.g. 'd', 32-bit integers)"""
    if all(cur_mi.PixelFormat in ('f', 'b', 'B', 'h', 'H', '?') for cur_mi in mi_list if cur_mi is not None):
        return np.float32
    return np.float64


def _OpenIfClosed(mifile):
    """Opens an MIfile for reading if it is not open (e.g. stack loaded with OpenFiles=False).
    Returns True if it was opened here: the caller closes it after reading"""
    if mifile.IsOpenReading():
        return False
    mifile.OpenForReading()
    return True


def _SelectLagIndexes(stack, idx_list=None, excludeIdxs=[]):
    """Sorted list of valid lag indexes of a stack, restricted to idx_list and without excludeIdxs.
 
    MIstack.LoadFiles() gets each lag index from the last integer in the MIfile filename:
    if that fails, the index is None, which cannot be sorted or used as a lag.
    Such files are ignored here, with one logging.warning for each of them.
    """
    if idx_list is None:
        idx_list = stack.IdxList
    # one warning for every MIfile that is dropped because its lag index is None
    if (None in idx_list) and (None not in excludeIdxs):
        fnames = stack.GetFilename()
        for pos, idx in enumerate(stack.IdxList):
            if idx is None:
                logger.warning('MIstack: no lag index could be read from the filename of MIfile #{0} ({1}). '
                                'This MIfile is ignored'.format(pos, fnames[pos]))
    valid = (set(idx_list) & set(stack.IdxList)) - set(excludeIdxs)
    return sorted(i for i in valid if i is not None)
 
 
def Export(mi_path, metadata_filename, stack=None, data=None, idx_list=None,
           zRange=None, cropROI=None, excludeIdxs=[], mi_prefix='', mi_ext='.dat',
           merge=False, metadata=None, extra_sections=None):
    """Export a MIstack (or a 4D array) to new binary file(s) and metadata file
 
    Exactly one of `stack` and `data` must be given.
 
    Parameters
    ----------
    mi_path : if merge is False: destination folder (created if needed), where one
                  MIfile per lag index is written, named
                  mi_prefix + zero-padded lag index + mi_ext
                  (lag indexes are preserved: the folder can be reloaded with LoadFolder)
              if merge is True: filename of the single binary file to be written
    metadata_filename : filename of the exported metadata (shared by all files)
    stack : MIstack to be exported. Every MIfile is cropped in time (zRange)
            and/or space (cropROI) and written to disk (one MIfile in RAM at a time)
    data : 4D array [len(idx_list), n_images, height, width] to be exported instead of a stack.
           In this case idx_list is mandatory (lag index of each element along axis 0)
           and zRange, cropROI and excludeIdxs are ignored. Metadata are generated
           from the array shape plus the entries of `metadata`
           (pixel format defaults to 'f' if 'px_format' is not in metadata)
    idx_list : if stack: lag indexes to be exported (None: all of stack.IdxList)
    zRange : (stack only) range of images to be exported. If None, all images
    cropROI : (stack only) ROI to be exported. If None, full images
    excludeIdxs : (stack only) lag indexes not to be exported
    mi_prefix, mi_ext : prefix and extension (without digits) of exported filenames
              (only used if merge is False)
    merge : if False (default), export one binary file per MIfile (per lag index).
            If True, concatenate all MIfiles along the z axis in one single binary file
            (C order, ordered as idx_list): the file is a 4D array with
            shape [n_lags, n_images, height, width]. Its metadata 'shape' is
            [n_lags*n_images, height, width], and two extra keys are saved in
            the MIfile section: 'stack_shape' (the 4D shape) and 'idx_list' (the lag indexes).
            The merged file is loaded as an MIstack by MIstack(mi_path, metadata_filename, Load=True)
    metadata : (optional) dict of entries that override the automatically generated
            ones in the 'MIfile' section of the metadata (e.g. 'fps', 'px_size', 'px_format')
    extra_sections : (optional) dict {section_name : dict}. Each entry is added to the
            exported metadata file as a new section (ignored when loading MIfiles/MIstack)
 
    Returns
    -------
    the filename of the merged file if merge is True, otherwise the list of exported filenames
    """
    assert (stack is None) != (data is None), 'Export: exactly one of stack and data must be given'
 
    # ---- what to export ----------------------------------------------------
    if data is not None:
        assert data.ndim == 4, 'data must be a 4D array [n_lags, n_images, height, width]'
        assert idx_list is not None and len(idx_list) == data.shape[0], \
            'if data is given, idx_list must have one lag index per element of data along axis 0'
        idx_sorted = [int(i) for i in idx_list]
        out_shape = [int(v) for v in data.shape[1:]]
        zs = 1
    else:
        assert stack._loaded, 'MIstack needs to be loaded first'
        idx_sorted = _SelectLagIndexes(stack, idx_list, excludeIdxs)
        assert len(idx_sorted) > 0, 'No MIfile to be exported'
        # NOTE: stack.Validate_zRange uses ImageNumber() = all files x images per file,
        # which is not the right size for a 'tau' stack: validate against one MIfile
        z0, z1, zs = [int(v) for v in MI.Validate_zRange(zRange, stack.ImgsPerMIfile)]
        roi = None if cropROI is None else MI.ValidateROI(list(cropROI), stack.ImageShape())
        if roi is None:
            img_h, img_w = stack.ImageShape()
        else:
            img_w, img_h = int(roi[2]), int(roi[3])
        out_shape = [len(range(z0, z1, zs)), int(img_h), int(img_w)]
    n_lag = len(idx_sorted)
 
    def _get_chunk(li, idx):
        if data is not None:
            return data[li]
        cur_mi = stack.MIfiles[stack.IdxList.index(idx)]
        assert isinstance(cur_mi, MI.MIfile), 'MIfile with lag index ' + str(idx) + ' is not loaded'
        return cur_mi.Read(zRange=[z0, z1, zs], cropROI=None if roi is None else list(roi))
 
    # ---- metadata (all within Config) --------------------------------------
    out_config = cf.Config()
    if stack is not None:
        out_config.Update(stack.MetaData, section='MIfile')
        # keys that only describe the source files are not exported (as in MIfile.Export())
        for key in ['filename', 'stack_shape', 'idx_list']:
            out_config.RemoveOption('MIfile', key)
        out_config.Update({'fps': float(stack.GetFPS()) / zs}, section='MIfile')
    else:
        out_config.Update({'px_format': 'f', 'fps': 1.0, 'px_size': 1.0}, section='MIfile')
    out_config.Update({'hdr_len': 0, 'gap_bytes': 0, 'endian': '', 'shape': out_shape}, section='MIfile')
    if metadata is not None:
        out_config.Update(metadata, section='MIfile')
    if merge:
        out_config.Update({'stack_shape': [n_lag] + out_shape,
                           'idx_list': idx_sorted,
                           'shape': [n_lag * out_shape[0], out_shape[1], out_shape[2]]}, section='MIfile')
    if extra_sections is not None:
        for sect_name in extra_sections.keys():
            out_config.AddSection(sect_name, extra_sections[sect_name])
 
    meta_dir = os.path.dirname(metadata_filename)
    if len(meta_dir) > 0:
        os.makedirs(meta_dir, exist_ok=True)
    out_config.Export(metadata_filename)
 
    # ---- write data (output MIfiles read their metadata from the file just exported)
    if merge:
        mi_dir = os.path.dirname(mi_path)
        if len(mi_dir) > 0:
            os.makedirs(mi_dir, exist_ok=True)
        out_mi = MI.MIfile(mi_path, metadata_filename)
        for li, idx in enumerate(idx_sorted):
            out_mi.WriteData(_get_chunk(li, idx), closeAfter=False)
            logger.debug('MIstack.Export: lag index {0} appended to {1}'.format(idx, mi_path))
        out_mi.Close()
        logger.info('MIstack.Export: {0} MIfiles merged into {1}'.format(n_lag, mi_path))
        return mi_path
 
    os.makedirs(mi_path, exist_ok=True)
    width = len(str(max(idx_sorted)))
    out_fnames = []
    for li, idx in enumerate(idx_sorted):
        out_fname = os.path.join(mi_path, mi_prefix + str(idx).zfill(width) + mi_ext)
        MI.MIfile(out_fname, metadata_filename).WriteData(_get_chunk(li, idx), closeAfter=True)
        out_fnames.append(out_fname)
        logger.debug('MIstack.Export: lag index {0} exported to {1}'.format(idx, out_fname))
    logger.info('MIstack.Export: {0} MIfiles exported to {1}'.format(len(out_fnames), mi_path))
    return out_fnames


class MIstack():
    """ Class containing a stack of MIfile sharing the same folder and configuration file """
    
    def __init__(self, MIfiles=None, MetaData=None, MetaDataSection='MIfile', Load=False, OpenFiles=True, StackType='tau'):
        """Initialize MIstack

        Parameters
        ----------
        MIfiles         : list of MIfiles (None: empty list). Can be a list of filenames, a list of MIfile objects
                          NOTE: MIfiles must have identical image shape (num_imgs, num_rows, num_cols)
                          It can also be one single MIfile (filename or MIfile object) holding
                          the whole stack, as written by Export() or CoarseGrain() with merge=True.
                          In this case, the 'MIfile' section of the metadata has
                          shape = [n_MIfiles*num_imgs, num_rows, num_cols],
                          stack_shape = [n_MIfiles, num_imgs, num_rows, num_cols] and,
                          optionally, idx_list (index of each MIfile, default: 0, 1, 2, ...).
                          The stack has n_MIfiles MIfiles of num_imgs images each,
                          all reading the same file (see LoadMergedFile).
                          If the metadata have no 'stack_shape', the file is a stack of one MIfile
        MetaData        : metadata common to all MIfiles. string or dict.
                          if string: filename of metadata file
                          if dict: dictionary with metadata.
                          If None and MIfiles is one single MIfile: the metadata of that MIfile
                          (for a filename: <filename without extension>_metadata.ini,
                          as written by CoarseGrain(merge=True))
        MetaDataSection : load subsection of the configuration parameters
                          it only used to load self.MetaData if MetaData is dict.
                          By contrast, it is used to load the single MIfile.MetaData: for that, the typical choice is 'MIfile'
        Load            : if True, load metadata and MIfiles directly upon initialization.
        OpenFiles       : if loading MIfiles, eventually open them for reading
        StackType       : {'tau','t'} 
                          if 't', interpret MIfiles as consecutive parts of a long experiment
                          if 'tau' (default), interpret different MIfiles as videos of the same time range
                          where what varies is a fourth dimension (e.g. z or tau).
                          Note: in practice, all functions are accessible independently of the stack type
                          but the distinction is made for the sake of clarity and for future implementations
        """

        # a new list for every stack (LoadFiles() appends to it)
        if MIfiles is None:
            MIfiles = []
        # one single MIfile, which can hold the whole stack (merged file)
        single_mi = None
        if isinstance(MIfiles, (str, os.PathLike, MI.MIfile)):
            single_mi = MIfiles if isinstance(MIfiles, MI.MIfile) else os.fspath(MIfiles)
            if MetaData is None:
                if isinstance(single_mi, MI.MIfile):
                    # copy: the metadata of the stack are modified when loading the merged file
                    MetaData = cf.Duplicate(single_mi.MetaData)
                else:
                    MetaData = os.path.splitext(single_mi)[0] + '_metadata.ini'
            MIfiles = [single_mi]
        self.MIfiles = MIfiles
        self.MetaData = MetaData
        self.IdxList = []
        self.MIshape = [0,0,0]
        self.ImgsPerMIfile = 0
        self.PixelFormat = '-'
        self.PixelDepth = 0
        self.StackType = StackType
        self._loaded = False
        if Load:
            self.LoadMetadata(MetaDataSection=MetaDataSection)
            if single_mi is not None:
                self.LoadMergedFile(single_mi, open_mifiles=OpenFiles)
            elif (len(MIfiles)>0):
                if (isinstance(MIfiles[0],str)):
                    self.LoadFiles(MIfiles, metadata_section='MIfile', open_mifiles=OpenFiles, replace_previous=True)
    
    def __repr__(self):
        return '<MIstack [%s]: %sx%sx%sx%sx%s bytes>' % (self.StackType, self.Count(), self.ImgsPerMIfile, self.ImgHeight, self.ImgWidth, self.PixelDepth)
    
    def __str__(self):
        str_res  = '\n|----------------|'
        str_res += '\n| MIstack class: |'
        str_res += '\n|----------------+---------------'
        str_res += '\n| MIfile number  : ' + str(self.Count())
        str_res += '\n| MIshape        : ' + str(self.MIshape) + ' px'
        str_res += '\n| Image number   : ' + str(self.ImageNumber())
        str_res += '\n| Pixel format   : ' + str(self.PixelFormat) + ' (' + str(self.PixelDepth) + ' bytes/px)'
        str_res += '\n| Stack type     : ' + str(self.StackType)
        str_res += '\n|----------------+---------------'
        return str_res

    def __del__(self):
        self.CloseAll()
        
    def IsStack(self):
        return True

    def LoadMetadata(self, MetaData=None, MetaDataSection=None):
        """Load metadata from dict or filename
        
        Parameters
        ----------
        MetaData : string, dict, or None. 
                    If None, just use self.Metadata to update class properties
                    If string or dict: load metadata from file or dict into a Config object and store it in self.Metadata
                                        Next, use this info to update class properties
        MetaDataSection : string or None
                    MIstack class assumes that the metadata object has relevant parameters in a section named 'MIfile'.
                    If this is already the case the input metadata, set MetaDataSection to None.
                    Otherwise, function will read the section called MetaDataSection and rename it to 'MIfile'.
        """
        if (MetaData is not None):
            self.MetaData = MetaData
        assert (self.MetaData is not None), 'No Metadata to be loaded'

        if type(self.MetaData) in [str, dict, collections.OrderedDict]:
            self.MetaData = cf.LoadMetadata(self.MetaData, SectionName=MetaDataSection)
        self.MetaData.RenameSection('MIfile', MetaDataSection)
        
        if 'MIfile' not in self.MetaData.GetSections():
            logger.warning('No MIfile section found in MIstack metadata (available sections: ' + str(self.MetaData.GetSections()) + ')')
        else:
            logger.debug('Now loading MIstack.MetaData from Config object. Available sections: ' + str(self.MetaData.GetSections()))

        self.MIshape = self.MetaData.Get('MIfile', 'shape', [0,0,0], int)
        self.hdrSize = self.MetaData.Get('MIfile', 'hdr_len', 0, int)
        self.gapBytes = self.MetaData.Get('MIfile', 'gap_bytes', 0, int)
        self.ImgsPerMIfile = self.MIshape[0]
        self.ImgHeight = self.MIshape[1]
        self.ImgWidth = self.MIshape[2]
        self.PxPerImg = self.ImgHeight * self.ImgWidth
        self.PixelFormat = self.MetaData.Get('MIfile', 'px_format', 'B', str)
        self.PixelDepth = MI._data_depth[self.PixelFormat]
        self.PixelDataType = MI._data_types[self.PixelFormat]
        self.FPS = self.MetaData.Get('MIfile', 'fps', 1.0, float)
        self.PixelSize = self.MetaData.Get('MIfile', 'px_size', 1.0, float)


    def LoadFiles(self, mi_fnames, metadata_section='MIfile', open_mifiles=True, replace_previous=False):
        """Load list of filenames
        
        Parameters
        ----------
        mi_fnames        : list of filenames (full path, str)
        open_mifiles     : if True, open each MIfile for reading
        replace_previous : if True, replace eventual preexisting list of MIfile
        """
        if (replace_previous or self.MIfiles is None):
            self.MIfiles = []
            self.IdxList = []
        for i in range(len(mi_fnames)):
            self.IdxList.append(sf.LastIntInStr(mi_fnames[i]))
            self.MIfiles.append(MI.MIfile(mi_fnames[i], self.MetaData.ToDict(section=metadata_section)))
            if open_mifiles:
                self.MIfiles[-1].OpenForReading()
        self._loaded = True

    def LoadMergedFile(self, mi_file, open_mifiles=True):
        """Load a stack saved in one single MIfile (by Export() or CoarseGrain() with merge=True)

        The 'MIfile' section of self.MetaData (load it first, with LoadMetadata) describes the
        whole file: shape = [n_MIfiles*num_imgs, num_rows, num_cols],
        stack_shape = [n_MIfiles, num_imgs, num_rows, num_cols] (C order: all images of the first
        MIfile, then all images of the second one, ...) and, optionally, idx_list
        (index of each MIfile; if missing, 0, 1, 2, ... with a warning).
        The stack gets n_MIfiles MIfile objects, all reading the same file, each one starting
        from its own first image (its 'hdr_len' is moved forward in the file).
        Afterwards, self.MetaData and the metadata of each MIfile are those of the MIfiles of a
        folder: shape = [num_imgs, num_rows, num_cols], without 'stack_shape' and 'idx_list'
        (so that files exported from this stack, e.g. by Export or CoarseGrain, do not inherit them).
        If the metadata have no 'stack_shape', the file is loaded as one MIfile (as LoadFiles([mi_file])).

        Parameters
        ----------
        mi_file      : filename, or MIfile object (only its filename is used)
        open_mifiles : if True, open each MIfile for reading (one file handle per MIfile)
        """
        assert isinstance(self.MetaData, cf.Config), 'MIstack.LoadMergedFile: metadata need to be loaded first'
        fname = mi_file.FileName if isinstance(mi_file, MI.MIfile) else os.fspath(mi_file)
        stack_shape = self.MetaData.Get('MIfile', 'stack_shape', None, int)
        if stack_shape is None:
            logger.debug('MIstack.LoadMergedFile: no stack_shape in metadata, ' + str(fname) + ' loaded as one MIfile')
            self.LoadFiles([fname], metadata_section='MIfile', open_mifiles=open_mifiles, replace_previous=True)
            return
        if (not isinstance(stack_shape, list)) or len(stack_shape) != 4 or min(stack_shape) < 1:
            raise ValueError('MIstack.LoadMergedFile: stack_shape must be [n_MIfiles, num_imgs, num_rows, num_cols], '
                             'with positive values, not ' + str(stack_shape))
        n_mi, n_img, n_rows, n_cols = stack_shape
        shape = self.MetaData.Get('MIfile', 'shape', None, int)
        if shape is not None and shape != [n_mi * n_img, n_rows, n_cols]:
            raise ValueError('MIstack.LoadMergedFile: shape {0} and stack_shape {1} in the metadata of {2} '
                             'do not match'.format(shape, stack_shape, fname))
        idx_list = self.MetaData.Get('MIfile', 'idx_list', None, int)
        if idx_list is None:
            logger.warning('MIstack.LoadMergedFile: no idx_list in the metadata of {0}. '
                           'MIfile indexes set to 0...{1}'.format(fname, n_mi - 1))
            idx_list = list(range(n_mi))
        if not isinstance(idx_list, list):
            idx_list = [idx_list]
        if len(idx_list) != n_mi:
            raise ValueError('MIstack.LoadMergedFile: idx_list has {0} elements, but stack_shape {1} '
                             'has {2} MIfiles'.format(len(idx_list), stack_shape, n_mi))

        # from now on, metadata of one MIfile of the stack (copy: self.MetaData can be the caller's Config)
        self.MetaData = cf.Duplicate(self.MetaData)
        self.MetaData.Set('MIfile', 'shape', [n_img, n_rows, n_cols])
        for key in ['stack_shape', 'idx_list']:
            self.MetaData.RemoveOption('MIfile', key)
        self.LoadMetadata()
        bytes_per_mi = n_img * (self.PxPerImg * self.PixelDepth + self.gapBytes)
        self.MIfiles = []
        self.IdxList = []
        for mi_pos, idx in enumerate(idx_list):
            mi_meta = self.MetaData.ToDict(section='MIfile')
            mi_meta['hdr_len'] = int(self.hdrSize + mi_pos * bytes_per_mi)
            self.MIfiles.append(MI.MIfile(fname, mi_meta))
            self.IdxList.append(int(idx))
            if open_mifiles:
                self.MIfiles[-1].OpenForReading()
        self._loaded = True
        logger.debug('MIstack.LoadMergedFile: {0} MIfiles loaded from {1}'.format(n_mi, fname))

    def MIindexes(self):
        return self.IdxList    
    def GetMIfiles(self):
        return self.MIfiles    
    def GetFilename(self, absPath=False):
        res = []
        for cur_mi in self.MIfiles:
            if absPath:
                res.append(os.path.abspath(cur_mi.FileName))
            else:
                res.append(cur_mi.FileName)
        return res
    def GetMIfile(self, MI_idx):
        """MIfile at position MI_idx (0-based) in the stack, None if MI_idx is out of range"""
        if (MI_idx>=0 and MI_idx<len(self.MIfiles)):
            return self.MIfiles[MI_idx]
        else:
            return None
    def Count(self):
        return len(self.MIfiles)    
    def GetMetadata(self, section=None):
        assert isinstance(self.MetaData, cf.Config), 'MetaData not loaded yet: ' + str(self.MetaData)
        return self.MetaData.ToDict(section=section)
    def ImageShape(self):
        return (self.MIshape[1], self.MIshape[2])
    def ImageHeight(self):
        return int(self.ImgHeight)
    def ImageWidth(self):
        return int(self.ImgWidth)    
    def ImageNumber(self):
        return len(self.MIfiles)*self.ImgsPerMIfile    
    def DataFormat(self):
        return self.PixelFormat
    def ValidateROI(self, ROI):
        return MI.ValidateROI(ROI, self.ImageShape())
    def Validate_zRange(self, zRange, replaceNone=True):
        return MI.Validate_zRange(zRange, self.ImageNumber(), replaceNone)
    def GetFPS(self):
        return float(self.FPS)
    def GetPixelSize(self):
        return float(self.PixelSize)

    def OpenForReading(self):
        if (self.MIfiles is not None):
            for midx in range(len(self.MIfiles)):
                if isinstance(self.MIfiles[midx], MI.MIfile):
                    self.MIfiles[midx].OpenForReading()
    def Close(self):
        self.CloseAll()
    def CloseAll(self):
        if (self.MIfiles is not None):
            for midx in range(len(self.MIfiles)):
                if isinstance(self.MIfiles[midx], MI.MIfile):
                    self.MIfiles[midx].Close()
    
    def ReadAll(self, zRange=None, cropROI=None):
        return [_MI.Read(zRange=zRange, cropROI=cropROI) for _MI in self.MIfiles]
    
    def GetImage(self, img_idx, MI_idx=None, cropROI=None, buffer=None, buf_indexes=None, buffer_crop=True):
        """Read single image from MIfile
        
        Parameters
        ----------
        img_idx : index of the image, 0-based. If -N, it will get the Nth last image
        MI_idx  : index of the MIfile from which the image has to be read.
                  if MI_idx is None, the stack is considered as a 't' stack, and 
                  img_idx ranges from 0 to ImageNumber() and is interpreted as the 
                  index of the image since the beginning of the stack (MI #0).
                  In this case, the MIfile containing the image is calculated at runtime
                  Otherwise, if MI_idx is given, img_idx ranges from 0 to ImgsPerMIfile
        cropROI : if None, full image is returned
                  otherwise, [topleftx (0-based), toplefty (0-based), width, height]
                  width and/or height can be -1 to signify till the end of the image
        buffer  : None or 3D array. Buffer of images already read
        buf_indexes : None or list of indexes of images in buffer. 
                      If None, buf_indexes = [0, 1, ..., buffer.shape[0]-1]
        buffer_crop : if True, assume that images in buffer need to be cropped to specific ROI
                      otherwise, assume that images in buffer are already cropped to specific ROI
        """
        if MI_idx is None:
            MI_idx = img_idx // self.ImgsPerMIfile
            img_in_mi = img_idx % self.ImgsPerMIfile
            search_idx_in_buffer = img_idx
        else:
            img_in_mi = img_idx
            search_idx_in_buffer = img_idx + MI_idx * self.ImgsPerMIfile
        idx_in_buffer = MI.ValidateBufferIndex(search_idx_in_buffer, buffer, buf_indexes)
        if (idx_in_buffer is None):
            return self.MIfiles[MI_idx].GetImage(img_in_mi, cropROI=cropROI)
        else:
            cropROI = self.ValidateROI(cropROI)
            if (buffer_crop):
                return buffer[idx_in_buffer][cropROI[1]:cropROI[1]+cropROI[3],cropROI[0]:cropROI[0]+cropROI[2]]
            else:
                return buffer[idx_in_buffer]
    
    def GetTimetrace(self, pxLocs, zRange=None, idx_list=None, excludeIdxs=[], returnCoords=False,\
                         squeezeResult=True, readConsecutive=1, lagFlip=False, zStep=1, mask_cropROI=None):
        """Returns (t, tau) data for a given set of pixels (assumes self.StackType=='tau')
        
        Parameters
        ----------
        pxLocs :          list of pixel locations, each location being a tuple (row, col)
        zRange :          range of time (or z) slices to sample
        idx_list :         list of lagtimes. If None, all available lagtimes will be loaded,
                          except the ones eventually contained in excludeLags
        excludeIdxs:      if idx_list is None, list of lagtimes to be excluded
        returnCoords :    if True, also returns the list of times, lagtimes and lagsigns
        squeezeResult :   if True, squeeze the output numpy array to remove dimensions if size along axis is 1
        readConsecutive : positive integer. Number of consecutive pixels to read starting from each pxLoc
                          if >1 the output will still be a 3D array, but the first dimension will be
                          len(pxLoc) x readConsecutive
        lagFlip :     boolean parameter (or string=='BOTH'), useful when MI index is a lagtime (e.g. for correlation maps)
                          if False: standard correlations will be returned
                          if True: correlations having the given time as second correlated time
                                   will be returned if available
                          if 'BOTH': both signs will be stitched together
        
        Returns
        -------
        res:              If only one pixel was asked, single 2D array: one row per time delay
                          Otherwise, 3D array, one matrix per pixel
        if returnCoords is True:
        tvalues:          list of image times
        idx_list:          list of lagtimes, in image units. All elements are also contained in self.cmapStack.IdxList
                          if lagFlip=='BOTH' lags are duplicated, first descending and then ascending
        lagFlip:          boolean value or list of boolean values indicating whether the lagtime is flipped
                          if signle boolean values, all values are interpreted as equally flipped
        """
        
        assert self._loaded, 'MIstack needs to be loaded first'
        if idx_list is None:
            idx_list = self.IdxList
        lagSet = (set(idx_list) & set(self.IdxList)) - set(excludeIdxs)
        if (lagFlip=='BOTH'):
            lagList_pos = list(lagSet).copy()
            lagList_pos.sort()
            listFlip_pos = list(np.ones_like(lagList_pos, dtype=bool)*False)
            lagList_neg = list(lagSet).copy()
            lagList_neg.sort(reverse=True)
            # 0 is only counted once
            if 0 in lagList_neg:
                lagList_neg.remove(0)
            listFlip_neg = list(np.ones_like(lagList_neg, dtype=bool)*True)
            idx_list = lagList_neg+lagList_pos
            lagFlip = listFlip_neg+listFlip_pos
        else:
            idx_list = list(lagSet)
            idx_list.sort(reverse=lagFlip)
        
        # all MIfiles have ImgsPerMIfile images (it used to read them from MIfiles[1],
        # which does not exist in a stack of one MIfile)
        tvalues = list(range(*[int(v) for v in MI.Validate_zRange(zRange, self.ImgsPerMIfile)]))
        res = self.GetValues(pxLocs, tvalues, idx_list, do_squeeze=squeezeResult, readConsecutive=readConsecutive, lagFlip=lagFlip, zStep=zStep, mask_cropROI=mask_cropROI)
        
        if returnCoords:
            return res, tvalues, idx_list, lagFlip
        else:
            return res
        
    def GetValues(self, pxLocs, tList, idx_list, do_squeeze=True, readConsecutive=1, lagFlip=False, zStep=1, mask_cropROI=None):
        """Get values relative to a bunch of pixel location, time points and lags (assumes self.StackType=='tau')
        
        Parameters
        ----------
        pxLocs:           pixel location [row, col] or list of pixel locations or list of 2D binary masks
                          In the case of binary mask, the whole image is read and averaged on the nonzero mask values
        tList :           time, in image units, or list of times
        idx_list:          MI index (must be present in self.IdxList)
                          or list of lagtimes
        do_squeeze :      if True, squeeze the output numpy array to remove dimensions if size along axis is 1
        readConsecutive : positive integer. Number of consecutive pixels to read starting from each pxLoc
                          if >1 the output will still be a 3D array, but the first dimension will be
                          len(pxLoc) x readConsecutive
        lagFlip:          boolean or list of boolean with same shape as lagList
                          indicates whether the time specified in tList is the smallest (lagFlip==False, default)
                          or the largest (lagFlip==True) of the two times that are correlated.
                          None is the same as False
        zStep:            Multiplicative factor for converting MIindex into lagtime (in image units)
                          Useful whenever the current MIfile was generated processing every N images
        mask_cropROI:     if working with masks, specify ROI to be loaded. Is shape should correspond to the mask

        Returns
        -------
        res :             array [pixel, lag, time] (with readConsecutive>1, the first axis has len(pxLocs) x readConsecutive
                          elements: the readConsecutive pixels of each location one after the other), eventually squeezed.
                          Values that are not available (lagFlip, with times smaller than the lag) are NaN.
                          dtype: float32 if all MIfiles have pixels exactly represented in float32 (px_format 'f', or
                          integers of 8 or 16 bits), float64 otherwise (e.g. 'd', 32-bit integers) and with masks (averages)

        Raises IOError if some of the images to be read are not in their MIfile (with pixels and with masks).
        MIfiles that are not open (OpenFiles=False) are only opened if needed (masks, consecutive pixels beyond
        the end of an image), and closed afterwards
        """

        assert self._loaded, 'MIstack needs to be loaded first'
        if (type(pxLocs[0]) not in [list, tuple, np.ndarray]):
            pxLocs = [pxLocs]
        if (len(np.array(pxLocs[0]).shape)>1):
            use_mask=True
            mask_avg = []
            for midx in range(len(pxLocs)):
                mask_avg.append(np.mean(pxLocs[midx]))
            logger.debug('Average ROIs: ' + str(mask_avg))
        else:
            use_mask=False
        if (type(tList) not in [list, tuple, np.ndarray]):
            tList = [tList]
        if (type(idx_list) not in [list, tuple, np.ndarray]):
            idx_list = [idx_list]
        if lagFlip is None:
            # NOTE: None used to mean True (all flipped)
            lagFlip = False
        if (type(lagFlip) not in [list, tuple, np.ndarray]):
            lagFlip = np.ones_like(idx_list, dtype=bool)*lagFlip
        readConsecutive = max(1, int(readConsecutive))
        n_px, n_lag, n_t = len(pxLocs), len(idx_list), len(tList)
        mi_list = [self.MIfiles[self.IdxList.index(idx_list[lidx])] for lidx in range(n_lag)]

        def _image_indexes(lidx, cur_mifile):
            """indexes of the images of cur_mifile to read for the times of tList (and positions of these times in tList)

            Raises IOError if some of them are not in cur_mifile"""
            t_arr = np.asarray(tList, dtype=np.int64).reshape(-1)
            if lagFlip[lidx]:
                # tList is in units of MIfile frames, lags in image units (one frame every zStep images)
                shift = int(idx_list[lidx]/zStep)
                t_pos = np.flatnonzero(t_arr >= shift)
                img_idxs = t_arr[t_pos] - shift
            else:
                img_idxs, t_pos = t_arr, np.arange(n_t)
            if np.any(img_idxs < 0) or np.any(img_idxs >= int(cur_mifile.ImgNumber)):
                raise IOError('MIstack.GetValues: image indexes out of range [0, {0}) for MIfile {1}'.format(
                    int(cur_mifile.ImgNumber), cur_mifile.FileName))
            return img_idxs, t_pos

        if use_mask:
            # averages on masks: float64
            res = np.full((n_px, n_lag, n_t), np.nan)
            for lidx, cur_mifile in enumerate(mi_list):
                if cur_mifile is None:
                    continue
                img_idxs, t_pos = _image_indexes(lidx, cur_mifile)
                close_after = _OpenIfClosed(cur_mifile)
                try:
                    for img_idx, tidx in zip(img_idxs, t_pos):
                        # each image is read once for all masks
                        cur_img = cur_mifile.GetImage(img_idx=img_idx, cropROI=mask_cropROI)
                        for pidx in range(n_px):
                            res[pidx, lidx, tidx] = np.nanmean(np.multiply(cur_img, pxLocs[pidx], dtype=np.float64)) * 1.0/mask_avg[pidx]
                finally:
                    if close_after:
                        cur_mifile.Close(read=True, write=False)
            if readConsecutive>1:
                # as many rows as pixels read (all equal for one mask)
                res = np.repeat(res, readConsecutive, axis=0)
        else:
            # final layout [pixel (x readConsecutive), lag, time], allocated once
            res = np.full((n_px * readConsecutive, n_lag, n_t), np.nan, dtype=_GetValuesDtype(mi_list))
            rows = np.asarray([loc[0] for loc in pxLocs], dtype=np.int64)
            cols = np.asarray([loc[1] for loc in pxLocs], dtype=np.int64)
            # pixels are read from memory-mapped files (one mapping per file, shared by the MIfiles of a merged file):
            # only the pages holding the requested pixels are read
            file_maps = {}
            try:
                for lidx, cur_mifile in enumerate(mi_list):
                    if cur_mifile is None:
                        continue
                    img_idxs, t_pos = _image_indexes(lidx, cur_mifile)
                    if len(t_pos) == 0:
                        continue
                    width, px_per_img = int(cur_mifile.ImgWidth), int(cur_mifile.PxPerImg)
                    # [location, consecutive pixel] -> flattened: row of res
                    px_idx = ((rows * width + cols)[:, None] + np.arange(readConsecutive)[None, :]).reshape(-1)
                    if np.any(px_idx < 0) or np.any(px_idx >= px_per_img):
                        # pixels read beyond the end of the image (e.g. readConsecutive from the last pixels):
                        # contiguous pixels of the file are read, as they are stored
                        close_after = _OpenIfClosed(cur_mifile)
                        try:
                            for img_idx, tidx in zip(img_idxs, t_pos):
                                for pidx in range(n_px):
                                    res[pidx*readConsecutive:(pidx+1)*readConsecutive, lidx, tidx] = cur_mifile._read_pixels(px_num=readConsecutive,
                                        seek_pos=cur_mifile._get_offset(img_idx=img_idx, row_idx=rows[pidx], col_idx=cols[pidx]))
                        finally:
                            if close_after:
                                cur_mifile.Close(read=True, write=False)
                        continue
                    fname = cur_mifile.FileName
                    if fname not in file_maps:
                        file_maps[fname] = MI._map_file(fname)
                    pixels = cur_mifile._map_pixels(file_maps[fname])
                    try:
                        res[:, lidx, t_pos] = pixels[img_idxs[:, None], px_idx[None, :]].T
                    finally:
                        del pixels
            finally:
                # release the files (also after an error: on Windows, a mapped file cannot be deleted
                # or overwritten, and the traceback of the error would keep it mapped)
                file_maps.clear()

        if do_squeeze:
            return np.squeeze(res)
        else:
            return res



    def CoarseGrain(self, bin_x=1, bin_y=None, bin_t=1, bin_tau=None,
                    out_path='.', out_prefix='cg_', out_ext='.dat', merge=False,
                    zRange=None, cropROI=None, idx_list=None, excludeIdxs=[],
                    px_format='f', max_ram_gb=16.0, open_files=True,
                    n_threads=None, log_every_nbins=1):
        """Coarse-grains a stack by averaging on bin_x * bin_y pixels, bin_t images and bin_tau lagtimes
 
        Every output pixel (metapixel) is the average of the stored values over the
        bin_y*bin_x original pixels it covers, over bin_t consecutive time points and,
        for 'tau' stacks, over bin_tau consecutive lagtimes.
        The spatial and temporal coarse-graining is done independently on each lagtime by
        MIfile.CoarseGrain (frame by frame, in parallel on n_threads threads). If bin_tau>1
        and/or merge is True, these intermediate coarse-grained MIfiles are written to a
        temporary folder (removed at the end), then averaged on groups of bin_tau lagtimes
        and/or merged into one single file. Only one coarse-grained MIfile
        (n_T x ny x nx) is ever held in RAM, never the whole 4D array.
        The coarse-graining parameters are saved in the exported metadata file,
        in a separate section called 'CoarseGrain'.
 
        If a bin is larger than the stack dimension along that axis (ROI smaller than
        one metapixel, image range shorter than bin_t, fewer lagtimes than bin_tau),
        a warning is logged and the bin size is reduced to the stack dimension.
 
        Parameters
        ----------
        bin_x : number of adjacent pixels averaged along x (columns, image width). Default 1
        bin_y : number of adjacent pixels averaged along y (rows, image height).
                If None (default), bin_y=bin_x
                Pixels beyond the last complete metapixel on the right/bottom edge are discarded
        bin_t : number of consecutive images (time points) averaged together. Default 1
                The last incomplete bin is discarded
        bin_tau : number of consecutive lagtimes (MIfiles) averaged together.
                Only applies if self.StackType=='tau'. If None or 1, no binning along tau.
                The last incomplete group of lags is discarded. The lag index assigned to each
                group is the (rounded) mean of the lag indexes in the group
        out_path : if merge is False: folder where the coarse-grained MIfiles and metadata are
                   written (one MIfile per coarse-grained lagtime, named
                   out_prefix + zero-padded lag index + out_ext; metadata are saved as
                   out_prefix + 'metadata.ini' in the same folder)
                   if merge is True: filename of the single binary file to be written
                   (metadata are saved next to it, as <out_path without extension>_metadata.ini)
        out_prefix, out_ext : prefix and extension (without digits) of output MIfiles.
                   Only used if merge is False
        merge : if False, one MIfile per lagtime is written.
                If True, all lagtimes are concatenated in one single binary file with C-ordered
                shape [n_lags, n_T, ny, nx] (see Export for details)
        zRange : range of images (time points) to be coarse-grained, [min, max, step] or
                 [min, max] in original image units. If None, all images are used.
        cropROI : [topleftx, toplefty, width, height], restrict to a region of the image
        idx_list : list of lag indexes to coarse-grain. If None, all of self.IdxList
        excludeIdxs : lag indexes to be skipped
        px_format : pixel format of the output (default 'f': 32-bit float)
                   With integer formats, averages are rounded to the nearest integer
                   (with bin_tau > 1, the averages of each lagtime are rounded before the average on lagtimes)
        max_ram_gb : raise MemoryError if a coarse-grained MIfile (n_T x ny x nx)
                   is larger than this
        open_files : open the returned MIstack (or MIfile, if merge is True) for reading
        n_threads : number of threads used by MIfile.CoarseGrain (None: os.cpu_count())
        log_every_nbins : passed to MIfile.CoarseGrain: log a debug message every
                   log_every_nbins time bins completed. If 0, disabled
 
        Returns
        -------
        if merge is False: cg_stack, MIstack (same StackType as self), with ImgsPerMIfile=n_T,
            image shape (ny, nx), fps = fps/(bin_t*zStep), px_size = px_size*bin_x
            (if bin_x!=bin_y, px_size refers to the x direction).
            The lag indexes (cg_stack.IdxList) are still expressed in ORIGINAL image units.
        if merge is True: MIfile object of the merged binary file, with shape
            [n_lags*n_T, ny, nx] (the 4D shape [n_lags, n_T, ny, nx] and the lag indexes are in
            the metadata keys 'stack_shape' and 'idx_list'). To load it as an MIstack (one MIfile
            per lagtime): MIstack(merged_mifile, Load=True), or MIstack(out_path, Load=True)

        Section 'CoarseGrain' of the exported metadata file contains: bin_x, bin_y,
        bin_t, bin_tau (after eventual adaptation), zRange, ROI, idx_used (original lags read),
        idx_out (lag index assigned to each lagtime), frame_centers (central time of each
        time bin, in original image units) and source_folder (folder of the coarse-grained MIfiles).
        Correlation maps are coarse-grained with CorrMaps.CoarseGrain(), which writes a correlation map folder
        """
        assert self._loaded, 'MIstack needs to be loaded first'
        bin_x = int(bin_x)
        bin_y = bin_x if bin_y is None else int(bin_y)
        bin_t = int(bin_t)
        assert bin_x >= 1 and bin_y >= 1 and bin_t >= 1, 'bin_x, bin_y and bin_t must be positive integers'
        if bin_tau is None:
            bin_tau = 1
        bin_tau = int(bin_tau)
        assert bin_tau >= 1, 'bin_tau must be a positive integer'
        if bin_tau > 1 and self.StackType != 'tau':
            logger.warning('MIstack.CoarseGrain: bin_tau only applies to stacks with StackType=="tau". Ignored')
            bin_tau = 1
 
        # ---- lag axis ----------------------------------------------------------
        idx_sorted = _SelectLagIndexes(self, idx_list, excludeIdxs)
        n_lag_in = len(idx_sorted)
        assert n_lag_in > 0, 'No lagtime to be coarse-grained'
        if bin_tau > n_lag_in:
            logger.warning('MIstack.CoarseGrain: bin_tau={0} is larger than the number of lagtimes ({1}). '
                            'bin_tau set to {1}'.format(bin_tau, n_lag_in))
            bin_tau = n_lag_in
        n_lag = n_lag_in // bin_tau
        idx_used = [int(i) for i in idx_sorted[:n_lag * bin_tau]]
        idx_out = [int(round(float(np.mean(idx_used[g * bin_tau:(g + 1) * bin_tau])))) for g in range(n_lag)]
 
        # ---- time axis ---------------------------------------------------------
        # NOTE: self.Validate_zRange uses ImageNumber() = all files x images per file,
        # which is not the right size for a 'tau' stack: validate against one MIfile
        z0, z1, zs = [int(v) for v in MI.Validate_zRange(zRange, self.ImgsPerMIfile)]
        n_times = len(range(z0, z1, zs))
        if n_times == 0:
            raise ValueError('MIstack.CoarseGrain: no image in zRange ' + str([z0, z1, zs]))
        if bin_t > n_times:
            logger.warning('MIstack.CoarseGrain: selected range ({0} images) is shorter than bin_t={1}. '
                            'bin_t set to {0}'.format(n_times, bin_t))
            bin_t = n_times
        n_T = n_times // bin_t
        zr = [z0, z1, zs]
 
        # ---- space axes ----------------------------------------------------------
        roi = MI.ValidateROI(None if cropROI is None else list(cropROI), self.ImageShape(), replaceNone=True)
        x0, y0, w, h = [int(v) for v in roi]
        if bin_x > w:
            logger.warning('MIstack.CoarseGrain: ROI width ({0} px) is smaller than bin_x={1}. '
                            'bin_x set to {0}'.format(w, bin_x))
            bin_x = w
        if bin_y > h:
            logger.warning('MIstack.CoarseGrain: ROI height ({0} px) is smaller than bin_y={1}. '
                            'bin_y set to {0}'.format(h, bin_y))
            bin_y = h
        ny, nx = h // bin_y, w // bin_x
 
        if bin_x != bin_y:
            logger.warning('MIstack.CoarseGrain: bin_x != bin_y. Metadata px_size refers to the x direction')
        cg_metadata = {'bin_x': bin_x, 'bin_y': bin_y, 'bin_t': bin_t, 'bin_tau': bin_tau,
                       'zRange': zr, 'ROI': [x0, y0, w, h],
                       'idx_used': idx_used, 'idx_out': idx_out,
                       'frame_centers': [float(z0 + (j * bin_t + (bin_t - 1) / 2.0) * zs) for j in range(n_T)],
                       'source_folder': os.path.dirname(os.path.abspath(self.MIfiles[self.IdxList.index(idx_used[0])].FileName))}
        if merge:
            meta_fname = os.path.splitext(out_path)[0] + '_metadata.ini'
            final_dir = os.path.dirname(os.path.abspath(out_path))
        else:
            meta_fname = os.path.join(out_path, out_prefix + 'metadata.ini')
            final_dir = os.path.abspath(out_path)
        os.makedirs(final_dir, exist_ok=True)
 
        # ---- step 1: spatial + temporal coarse-graining of each lagtime (MIfile.CoarseGrain)
        # directly in the output folder if no further processing is needed,
        # otherwise in a temporary folder
        direct = (bin_tau == 1) and (not merge)
        tmp_dir = None if direct else tempfile.TemporaryDirectory(dir=final_dir, prefix='cg_tmp_')
        work_dir = final_dir if direct else tmp_dir.name
        work_meta = meta_fname if direct else os.path.join(work_dir, 'metadata.ini')
        try:
            width_used = len(str(max(idx_used)))
            mi_list = []
            for idx in idx_used:
                cur_mi = self.MIfiles[self.IdxList.index(idx)]
                assert isinstance(cur_mi, MI.MIfile), 'MIfile with lag index ' + str(idx) + ' is not loaded'
                step1_fname = os.path.join(work_dir, out_prefix + str(idx).zfill(width_used) + out_ext)
                mi_list.append(cur_mi.CoarseGrain(bin_x=bin_x, bin_y=bin_y, bin_t=bin_t, out_path=step1_fname,
                                                  zRange=list(zr), cropROI=[x0, y0, w, h], px_format=px_format,
                                                  max_ram_gb=max_ram_gb, n_threads=n_threads,
                                                  log_every_nbins=log_every_nbins, metadata_filename=work_meta))
                logger.debug('MIstack.CoarseGrain: lag index {0} coarse-grained'.format(idx))
 
            # ---- stack-level metadata (shared by all output files) ------------------------
            cg_config = cf.Config()
            cg_config.Update(mi_list[-1].MetaData, section='MIfile')
            if merge:
                cg_config.Update({'stack_shape': [n_lag, n_T, ny, nx], 'idx_list': idx_out,
                                  'shape': [n_lag * n_T, ny, nx]}, section='MIfile')
            cg_config.AddSection('CoarseGrain', cg_metadata)
            cg_config.Export(meta_fname)
 
            # ---- step 2: average on groups of bin_tau lagtimes and/or merge ---------------------
            if direct:
                out_fnames = [m.GetFilename() for m in mi_list]
            else:
                width_out = len(str(max(idx_out)))
                out_fnames = []
                int_output = np.dtype(MI._data_types[px_format]).kind in 'iu'
                merged_mi = MI.MIfile(out_path, meta_fname) if merge else None
                for g in range(n_lag):
                    acc_sum, acc_cnt = None, None
                    for cur_mi in mi_list[g * bin_tau:(g + 1) * bin_tau]:
                        arr = np.asarray(cur_mi.Read(closeAfter=True), dtype=np.float64)
                        finite = np.isfinite(arr)
                        if acc_sum is None:
                            acc_sum, acc_cnt = np.where(finite, arr, 0.0), finite.astype(np.float64)
                        else:
                            acc_sum += np.where(finite, arr, 0.0)
                            acc_cnt += finite
                    with np.errstate(invalid='ignore', divide='ignore'):
                        avg = np.where(acc_cnt > 0, acc_sum / acc_cnt, np.nan)
                    if int_output:
                        # rounded, as by MIfile.CoarseGrain() (casting would truncate the averages)
                        avg = np.rint(avg)
                    if merge:
                        merged_mi.WriteData(avg, closeAfter=False)
                    else:
                        fname = os.path.join(out_path, out_prefix + str(idx_out[g]).zfill(width_out) + out_ext)
                        MI.MIfile(fname, meta_fname).WriteData(avg, closeAfter=True)
                        out_fnames.append(fname)
                    logger.debug('MIstack.CoarseGrain: lagtime group {0}/{1} done'.format(g + 1, n_lag))
                for cur_mi in mi_list:
                    cur_mi.Close()
                if merge:
                    merged_mi.Close()
                    if open_files:
                        merged_mi.OpenForReading()
                    return merged_mi
        finally:
            if tmp_dir is not None:
                tmp_dir.cleanup()
 
        return MIstack(MIfiles=out_fnames, MetaData=meta_fname, MetaDataSection='MIfile',
                       Load=True, OpenFiles=open_files, StackType=self.StackType)
 
    def Export(self, mi_path, metadata_filename, zRange=None, cropROI=None, idx_list=None,
               excludeIdxs=[], mi_prefix='', mi_ext='.dat', merge=False, metadata=None,
               extra_sections=None):
        """Export a chunk of the stack to new file(s)
 
        Stack counterpart of MIfile.Export. Thin wrapper around the module-level function
        Export(), called with stack=self (see its documentation for the parameters)
 
        Returns
        -------
        the filename of the merged file if merge is True, otherwise the list of exported filenames
        """
        return Export(mi_path, metadata_filename, stack=self, zRange=zRange, cropROI=cropROI,
                      idx_list=idx_list, excludeIdxs=excludeIdxs, mi_prefix=mi_prefix, mi_ext=mi_ext,
                      merge=merge, metadata=metadata, extra_sections=extra_sections)
 
