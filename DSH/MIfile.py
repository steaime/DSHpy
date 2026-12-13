import os
import numpy as np
import struct
import collections
import logging

import threading
from concurrent.futures import ThreadPoolExecutor

from DSH import Config as cf
from DSH import SharedFunctions as sf

logger = logging.getLogger(__name__)

_data_depth = {'b':1, 'B':1, '?':1, 'h':2, 'H':2, 'i':4, 'I':4, 'f':4, 'd':8}
_data_types = {'b':np.int8, 'B':np.uint8, '?':bool, 'h':np.int16, 'H':np.uint16, 'i':np.int32, 'I':np.uint32, 'f':np.float32, 'd':np.float64}

# Arrays are converted to the pixel format and written to disk in chunks of at most this size (bytes),
# so that writing never makes a full-size copy of the array
WRITE_CHUNK_BYTES = 64 * 1024**2


def _native_dtype(px_format, endian=''):
    """numpy dtype of the pixels stored with given format and endianness ('', '<', '>')"""
    return np.dtype(_data_types[px_format]).newbyteorder(endian if endian else '=')


def _map_file(fname):
    """Read-only np.memmap (uint8) of a whole file. Raises IOError if the file is empty

    The file is released when the returned array, and every array using it as buffer, are deleted"""
    if os.path.getsize(fname) == 0:
        raise IOError('MI file read error: file {0} is empty'.format(fname))
    return np.memmap(fname, dtype=np.uint8, mode='r')


def _write_array(fh, data, px_format, max_chunk_elems=None):
    """Writes an array to an open binary file, cast to the pixel type of px_format (native byte order), in C order

    The array is cast and written in chunks of at most WRITE_CHUNK_BYTES (and max_chunk_elems elements):
    the bytes written are those of np.asarray(data).ravel().astype(_data_types[px_format]).tobytes(),
    without full-size copies of the array.

    Parameters
    ----------
    fh : binary file handle, open for writing
    data : array-like
    px_format : pixel format (see _data_types)
    max_chunk_elems : None, or maximum number of elements per chunk
    """
    data = np.asarray(data)
    if data.ndim == 0:
        data = data.reshape(1)
    out_dtype = np.dtype(_data_types[px_format])
    chunk_elems = max(1, WRITE_CHUNK_BYTES // max(out_dtype.itemsize, data.itemsize, 1))
    if max_chunk_elems is not None:
        chunk_elems = max(1, min(chunk_elems, int(max_chunk_elems)))
    if data.flags.c_contiguous:
        flat = data.reshape(-1)
        chunks = (flat[i:i+chunk_elems] for i in range(0, flat.size, chunk_elems))
    else:
        # chunks of the first axis (views): each one is made contiguous on its own
        row_elems = max(1, int(np.prod(data.shape[1:])))
        rows = max(1, chunk_elems // row_elems)
        chunks = (data[i:i+rows] for i in range(0, data.shape[0], rows))
    for chunk in chunks:
        # values that do not fit in out_dtype were reported before writing (CheckCastOverflow()):
        # no second warning from NumPy
        with np.errstate(over='ignore', invalid='ignore'):
            block = chunk.astype(out_dtype, order='C', copy=False)
        fh.write(memoryview(block).cast('B'))


def _warn_integer_pixels(px_format, stacklevel=4):
    """Warns that integer pixels are returned with their native type.
    The message is constant, so that Python shows it only once per calling location."""
    if np.dtype(_data_types[px_format]).kind in 'iu':
        sf.WarnOverflowRisk('Integer pixels are returned with their native type (e.g. uint8 for px_format "B"): '
                            'products, squares, sums and subtractions of these arrays silently wrap around on overflow. '
                            'Cast them first, e.g. img.astype(float) or DSH.SharedFunctions.AsFloatIfInteger(img)', stacklevel)


def MergeMIfiles(MergedFileName, MIfileList, MergedMetadataFile=None, MergeAxis=0, MoveAxes=[], FinalShape=None):
    """Merge multiple image files into one image file
    
    Parameters
    ----------
    MergedFileName : full path of the destination merged MIfile
    MIfileList : list of MIfile objects or of 2-element list [MIfilename, MedatData]
                 Image shape and pixel format must be the same for all MIfiles
    MergedMetadataFile : if not None, export metadata of merged file
    MergeAxis :  Stitch MIfiles along specific axis.
                 Default is 0 (z axis or time). MIfiles need to have the same shape
                 along the other axes
    MoveAxes :   list of couples of indices, of the form (ax_pos, ax_dest)
                 If not empty, after merging and before writing to output file, do a series of
                 np.moveaxis(res, ax_pos, ax_dest) moves
    FinalShape : if not None, reshape final output (eventually after moving axes) to given shape
                 Shape along the merged axis will be disregarded and automatically computed
                 (can set this to -1)
                 
    Returns
    -------
    outMIfile : merged MIfile 
    """
    
    if (len(MoveAxes)>0):
        if (type(MoveAxes[0]) is int):
            MoveAxes = [MoveAxes]
    logger.info('MIfile.MergeMIfiles() procedure started. ' + str(len(MIfileList)) + ' MIfiles to be merged into ' + str(MergedFileName))
    strLog = 'Merging along Axis ' + str(MergeAxis)
    if len(MoveAxes)>0:
        strLog += '; followed by np.moveaxis moves: ' + str(MoveAxes)
    if FinalShape is None:
        strLog += '. No final reshaping'
    else:
        strLog += '. Reshape output to ' + str(FinalShape)
    logger.info(strLog)
    
    # Load all MIfiles and generate output metadata
    mi_in_list = []
    out_meta = {
        'hdr_len' : 0,
        'shape' : [0, 0, 0],
        'px_format' : None,
        'fps' : 0.0,
        'px_size' : 0.0
        }
    for midx in range(len(MIfileList)):
        if (type(MIfileList[midx]) is list):
            add_mi = MIfile(MIfileList[midx][0], MIfileList[midx][1])
            logger.debug('MergeMIfiles(): adding new MIfile object with filename ' + str(MIfileList[midx][0]))
        else:
            add_mi = MIfileList[midx]
            logger.debug('MergeMIfiles(): adding existing MIfile object (' + str(MIfileList[midx].FileName) + ')')
        mi_in_list.append(add_mi)
        cur_format = add_mi.DataFormat()
        cur_MIshape = add_mi.GetShape()
        if (MergeAxis < 0):
            MergeAxis += len(cur_MIshape)
        out_meta['shape'][MergeAxis] += cur_MIshape[MergeAxis]
        if (midx == 0):
            for ax in range(len(cur_MIshape)):
                if ax!=MergeAxis:
                    out_meta['shape'][ax] = cur_MIshape[ax]
            out_meta['px_format'] = cur_format
            out_meta['fps'] = add_mi.GetFPS()
            out_meta['px_size'] = add_mi.GetPixelSize()
        else:
            for ax in range(len(cur_MIshape)):
                if (ax!=MergeAxis and out_meta['shape'][ax]!=cur_MIshape[ax]):
                    raise IOError('Cannot merge MIfiles of shapes ' + str(out_meta['shape']) +\
                                  ' and ' + str(cur_MIshape) + ' along axis ' + str(MergeAxis) +\
                                  ' (sizes on axis ' + str(ax) + ' do not match)')
            assert out_meta['px_format'] == cur_format, 'MIfiles should all have the same pixel format'
        logger.debug('Current shape is ' + str(cur_MIshape) + '. Output shape updated to ' + str(out_meta['shape']))
    
    if (FinalShape is not None):
        re_shape = list(FinalShape.copy())
        re_shape[MergeAxis] = int(np.prod(out_meta['shape']) / (re_shape[MergeAxis-1]*re_shape[MergeAxis-2]))
        #for move in MoveAxes:
        #    re_shape = sf.MoveListElement(re_shape, move[0], move[1])
        assert np.prod(re_shape)==np.prod(out_meta['shape']), 'An error occurred trying to reshape MIfile of shape ' + str(out_meta['shape']) +\
                             ' into shape ' + str(re_shape) + ': pixel number is not conserved (' + str(np.prod(re_shape)) +\
                             '!=' + str(np.prod(out_meta['shape'])) + ')!'
        out_meta['shape'] = list(re_shape)
        logger.debug('Output shape should be ' + str(re_shape))
        
    if (MergedMetadataFile is not None):
        conf = cf.Config()
        conf.Import(out_meta, section_name='MIfile')
        conf.Export(MergedMetadataFile)
    
    outMIfile = MIfile(MergedFileName, out_meta)
    if (MergeAxis==0 and len(MoveAxes)==0):
        for cur_mifile in mi_in_list:
            outMIfile.WriteData(cur_mifile.Read(closeAfter=True), closeAfter=False)
            logger.debug('MIfile ' + str(cur_mifile.FileName) + ' read and directly transfered to output MIfile')
        outMIfile.Close()
    else:
        write_data = mi_in_list[0].Read(closeAfter=True)
        logger.debug('Writing buffer initialized with first MIfile (' + str(mi_in_list[0].FileName) + '). Shape is ' + str(write_data.shape))
        for midx in range(1, len(mi_in_list)):
            cur_buf = mi_in_list[midx].Read(closeAfter=True)
            write_data = np.append(write_data, cur_buf, axis=MergeAxis)
            logger.debug('MIfile #' + str(midx) + ' (' + str(mi_in_list[midx].FileName) + ') with shape ' + str(cur_buf.shape) +\
                          ' appended to writing buffer along axis ' + str(MergeAxis) + '. Current shape is ' + str(write_data.shape))
        for move in MoveAxes:
            write_data = np.moveaxis(write_data, move[0], move[1])
            logger.debug('Axis ' + str(move[0]) + ' moved to position ' + str(move[1]) + '. Current shape is ' + str(write_data.shape))
        outMIfile.WriteData(write_data, closeAfter=True)
        logger.debug('Final buffer with shape ' + str(write_data.shape) + ' written to output MIfile ' + str(outMIfile.FileName))
    
    return outMIfile

def MIcrop(source_file, source_metadata, dest_file, dest_metadata, crop_zRange=None, crop_ROI=None):
    return MIcopy(source_file, source_metadata, dest_file, dest_metadata, crop_zRange=crop_zRange, crop_ROI=crop_ROI)

def MIcopy(source_file, source_metadata, dest_file, dest_metadata, crop_zRange=None, crop_ROI=None):
    """Crops or reslices a MIfile and saves it in a different file
    
    Parameters
    ----------
    source_file: full path of source MIfile
    source_metadata: full path of source metadata or dictionary with metadata
    dest_file: full path of destination MIfile
    dest_metadata: full path where to export destination metadata
    crop_zRange: crop zRange
    crop_ROI: crop ROI
    """
    cur_mi = MIfile(source_file, source_metadata)
    cur_mi.Export(dest_file, dest_metadata, zRange=crop_zRange, cropROI=crop_ROI)
    
def ValidateROI(ROI, ImageShape, replaceNone=False):
    """Validates a Region Of Interest (ROI)
    
    Parameters
    ----------
    ROI : [topleftx (0-based), toplefty (0-based), width, height]
              width and/or height can be -1 to signify till the end of the image
    ImageShape : shape of image [row_number, column_number]
    replaceNone : if True, converts None input into full image range

    Returns
    -------
    [topleftx, toplefty, width, height]: a new list (ROI is not modified, and can be a tuple).
    None if ROI is None and replaceNone is False
    """
    if (ROI is None):
        if replaceNone:
            return [0, 0, int(ImageShape[1]), int(ImageShape[0])]
        else:
            return None
    else:
        # a copy: the ROI given is never modified
        ROI = list(ROI)
        assert (ROI[0] >= 0 and ROI[0] < ImageShape[1]), 'Top left coordinate (' + str(ROI[0]) + ') must be in the range [0,' + str(ImageShape[1]-1) + ')'
        assert (ROI[1] >= 0 and ROI[1] < ImageShape[0]), 'Top left coordinate (' + str(ROI[1]) + ') must be in the range [0,' + str(ImageShape[0]-1) + ')'
        if (ROI[2] < 0):
            ROI[2] = int(ImageShape[1] - ROI[0])
        if (ROI[3] < 0):
            ROI[3] = int(ImageShape[0] - ROI[1])
        assert (ROI[2] + ROI[0] <= ImageShape[1]), 'ROI ' + str(ROI) + ' incompatible with image shape ' + str(ImageShape)
        assert (ROI[3] + ROI[1] <= ImageShape[0]), 'ROI ' + str(ROI) + ' incompatible with image shape ' + str(ImageShape)
        return ROI

def Validate_zRange(zRange, zSize, replaceNone=True):
    return sf.ValidateRange(zRange, zSize, MinVal=0, replaceNone=replaceNone)

def ValidateBufferIndex(img_idx, buffer=None, buf_indexes=None):
    """Checks if image index is already in buffer and returns buffer position

    Parameters
    ----------
    img_idx : index of the image, 0-based. If -N, it will get the Nth last image
    buffer  : None or 3D array. Buffer of images
    buf_indexes : None or list of indexes of images in buffer. 
                  If None, buf_indexes = [0, 1, ..., buffer.shape[0]-1]
    """
    if buffer is not None:
        if buf_indexes is None:
            if len(buffer) > img_idx:
                return img_idx
        else:
            if img_idx in buf_indexes:
                return buf_indexes.index(img_idx)
    return None

def ReadBinary(fname, shape, px_format, offset=0, endian=''):
    """ Read binary file to np.ndarray
    
    Parameters
    ----------
    fname : str, full path to file
    shape : tuple with shape of output array (int). It will dictate how many values to read
    px_format : char with pixel format (see _data_types)
    offset : int, start reading from offset, in bytes
    endian : {'>','<',''}. Use '>' to read big-endian, '<' to read little-endian, '' to use system default
    
    Returns
    -------
    res : ndarray with binary content, None if file is not found
    """
    if fname is None:
        return None
    elif os.path.isfile(fname):
        with open(fname, 'rb') as fraw:
            num_read_vals = int(np.prod(shape))
            fraw.seek(offset)
            buf = fraw.read(num_read_vals*_data_depth[px_format])
            if len(buf) < num_read_vals*_data_depth[px_format]:
                raise IOError('DSH.MIfile.ReadBinary: EOF encountered reading {0} values from {1}'.format(num_read_vals, fname))
            # native pixel type (e.g. uint8 for 'B'); copy() to return a writable array
            res = np.frombuffer(buf, dtype=_native_dtype(px_format, endian), count=num_read_vals).reshape(shape).copy()
            _warn_integer_pixels(px_format, stacklevel=4)
            return res
    else:
        logger.warning('DSH.MIfile.ReadBinary WARNING: binary file {0} not found. None returned'.format(fname))
        return None

def _pack_header_entry(elem):
    """Bytes of one entry of a binary header (see WriteBinary)"""
    if isinstance(elem, (bytes, bytearray)):
        return bytes(elem)
    if isinstance(elem, dict):
        fmt, value = elem['format'], elem['value']
    elif isinstance(elem, str):
        # format without values, e.g. '16x' (16 pad bytes)
        return struct.pack(elem)
    else:
        fmt, value = elem
    if isinstance(value, (list, tuple)):
        return struct.pack(fmt, *value)
    return struct.pack(fmt, value)

def WriteBinary(fname, data, data_format, hdr_list=None):
    """Write data to file

    Parameters
    ----------
    fname : str, full path to file
    data : numpy ndarray with data to be written
    data_format : char with pixel format (see _data_types)
    hdr_list : None, or list of entries written at the beginning of the binary file, before data. Each entry is
               a dict {'format': struct format, 'value': value} (as the WriteHeader of MIfile.OpenForWriting()),
               a pair (struct format, value), a struct format without values (e.g. '16x': 16 pad bytes) or bytes.
               value can be a list or tuple for formats with several values (e.g. ('2h', (1, 2)))
    """
    data = np.asarray(data)
    with open(fname, 'wb') as fwrite:
        if (hdr_list is not None):
            buf = bytes()
            logger.debug('writing {0} elements to binary header'.format(len(hdr_list)))
            for elem in hdr_list:
                buf += _pack_header_entry(elem)
            fwrite.write(buf)
        sf.CheckCastOverflow(data, _data_types[data_format],
                             context='MIfile.WriteBinary({0}, px_format={1})'.format(os.path.basename(str(fname)), data_format))
        _write_array(fwrite, data, data_format)

def GetMetadataKeys():
    return ['filename', 'hdr_len', 'gap_bytes', 'shape', 'px_format', 'endian', 'fps', 'px_size']


def CoarseGrainFrame(frame, bin_x, bin_y=None, return_sum_count=False):
    """Coarse-grains one 2D frame by averaging on bin_y * bin_x adjacent pixels
 
    Non-finite pixels (NaN, inf) are ignored in the averages.
    Rows/columns beyond the last complete metapixel (bottom/right edge) are discarded.
 
    Parameters
    ----------
    frame : 2D array (rows, columns)
    bin_x : number of adjacent pixels averaged along x (columns)
    bin_y : number of adjacent pixels averaged along y (rows). If None, bin_y=bin_x
    return_sum_count : if True, return (sum, count) instead of the average, where
        sum and count are the sum and the number of finite pixels in each metapixel.
        This allows to accumulate exact averages (also in the presence of NaNs)
        on many frames: average = sum(sums) / sum(counts)
 
    Returns
    -------
    2D float64 array with shape (rows//bin_y, columns//bin_x): the average
    (NaN for metapixels without finite pixels), or the tuple (sum, count)
    """
    frame = np.asarray(frame)
    if bin_y is None:
        bin_y = bin_x
    ny, nx = frame.shape[0] // bin_y, frame.shape[1] // bin_x
    blocks = frame[:ny * bin_y, :nx * bin_x].reshape(ny, bin_y, nx, bin_x)
    if frame.dtype.kind in 'biu':
        # integer pixels cannot be NaN: no need to check
        s = blocks.sum(axis=(1, 3), dtype=np.float64)
        c = np.full((ny, nx), float(bin_x * bin_y))
    else:
        finite = np.isfinite(blocks)
        s = np.where(finite, blocks, 0).sum(axis=(1, 3), dtype=np.float64)
        c = finite.sum(axis=(1, 3)).astype(np.float64)
    if return_sum_count:
        return s, c
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(c > 0, s / c, np.nan)
 

    
class MIfile():
    """ Class to read/write multi image file (MIfile) """
    
    def __init__(self, FileName, MetaData=None):
        """Initialize MIfile
        
        Parameters
        ----------
        FileName : filename of multi image file (full path, including folder)
                    it can be None: in this case Metadata will still be loaded
                                    in this case, if the option 'filename' is found in the Metadata, Filename will be updated
        MetaData : string, dict or none. 
                    if string: filename of metadata file
                    if dict: dictionary with metadata. 
                             dict keys will become options of the 'MIfile' section of the metadata
                    if None: metadata filename will be generated starting from FileName,
                             by removing the extension and adding _medatada.ini
                             ex: MIfile.dat > MIfile_metadata.ini
        """
        self.FileName = FileName
        self.ReadFileHandle = None
        self.WriteFileHandle = None
        # name of the file open for writing (it can be another file than FileName, see OpenForWriting())
        self.WritingFileName = None
        # if True, every read also checks that it starts within the file (CountBytes()). Image indexes
        # out of [0, ImageNumber()) and reads past the end of the file raise IOError anyway
        self.debugMode = False
        logger.debug('MIfile object created with filename ' + str(FileName))
        if (MetaData is None and FileName is not None):
            MetaData = os.path.splitext(FileName)[0] + '_metadata.ini'
            logger.debug('MIfile - Metadata filename automatically generated: ' + str(MetaData))
        self._load_metadata(MetaData)
    
    def __repr__(self):
        return '<MIfile: %s+%sx%sx%sx%s bytes>' % (self.hdrSize, self.ImgNumber, self.ImgHeight, self.ImgWidth, self.PixelDepth)
    
    def __str__(self):
        str_res  = '\n|---------------|'
        str_res += '\n| MIfile class: |'
        str_res += '\n|---------------+---------------'
        str_res += '\n| Filename      : ' + str(self.FileName)
        str_res += '\n| Header        : ' + str(self.hdrSize) + ' bytes'
        str_res += '\n| Shape         : ' + str(self.Shape) + ' px'
        str_res += '\n| Pixel format  : ' + str(self.Endianness) + str(self.PixelFormat) + ' (' + str(self.PixelDepth) + ' bytes/px)'
        str_res += '\n| Status        : '
        str_status = ''
        if (self.WriteFileHandle is not None):
            str_status = 'Open for writing'
        if (self.ReadFileHandle is not None):
            if (len(str_status)>0):
                str_status += ' and for reading'
            else:
                str_status = 'Open for reading'
        if (len(str_status)<=0):
            str_status = 'Closed'
        str_res += str_status
        str_res += '\n|---------------+---------------'
        return str_res

    def __del__(self):
        self.Close()

    def OpenForReading(self, fName=None):
        if (self.ReadFileHandle is None):
            if (fName is None):
                fName = self.FileName
            self.ReadFileHandle = open(fName, 'rb')
            self.ReadingFileName = fName
        
    def Read(self, zRange=None, cropROI=None, closeAfter=False):
        """Read data from MIfile
        
        Parameters
        ----------
        zRange : image index range, 0-based [minimum, maximum, step]
                if None, all images will be read
                Images out of the file raise IOError. An empty range (e.g. [5, 3]) gives no image
        cropROI : Region Of Interest to be read
                if None, full images will be read

        Returns
        -------
        res_3D : 3D numpy array
        """
        zRange = self.Validate_zRange(zRange)
        # image indexes are checked before reading
        z_list = self._image_range(zRange)
        self.OpenForReading()
        if (len(z_list) > 0 and z_list.step == 1 and cropROI is None and self.gapBytes==0):
            res_3D = self.GetStack(start_idx=z_list.start, imgs_num=len(z_list))
        else:
            # output allocated once, filled image by image
            roi = [int(v) for v in self.ValidateROI(cropROI, replaceNone=True)]
            res_3D = np.empty((len(z_list), roi[3], roi[2]), dtype=_native_dtype(self.PixelFormat, self.Endianness))
            band = None
            if roi[2] != int(self.ImgWidth):
                # buffer for the full-width rows containing the ROI
                band = np.empty((roi[3], int(self.ImgWidth)), dtype=res_3D.dtype)
            for k, img_idx in enumerate(z_list):
                self._read_roi_into(img_idx, roi, res_3D[k], band)
        if (closeAfter):
            self.Close()
        return res_3D

    def _read_roi_into(self, img_idx, roi, out, band=None):
        """Reads a ROI of one image into the C-contiguous 2D array out (shape [roi[3], roi[2]])

        The full-width rows containing the ROI are read at once (one seek and one read):
        directly into out if the ROI spans the whole image width, otherwise into band
        (2D array [roi[3], ImageWidth()], allocated if None), whose columns are then copied into out.

        Parameters
        ----------
        img_idx : image index (non-negative)
        roi : validated ROI [topleftx, toplefty, width, height] (ints)
        out : C-contiguous 2D array with the pixel dtype of the MIfile
        band : None or buffer for the full-width rows
        """
        seek_pos = self._get_offset(img_idx=img_idx, row_idx=roi[1], col_idx=0)
        if roi[2] == int(self.ImgWidth):
            self._read_pixels_into(out, seek_pos)
        else:
            if band is None:
                band = np.empty((roi[3], int(self.ImgWidth)), dtype=out.dtype)
            self._read_pixels_into(band, seek_pos)
            out[...] = band[:, roi[0]:roi[0]+roi[2]]
        return out

    def GetImage(self, img_idx, cropROI=None, buffer=None, buf_indexes=None, buffer_crop=True):
        """Read single image from MIfile
        
        Parameters
        ----------
        img_idx : index of the image, 0-based. If -N, it will get the Nth last image
        cropROI : if None, full image is returned
                  otherwise, [topleftx (0-based), toplefty (0-based), width, height]
                  width and/or height can be -1 to signify till the end of the image
        buffer  : None or 3D array. Buffer of images already read
        buf_indexes : None or list of indexes of images in buffer. 
                      If None, buf_indexes = [0, 1, ..., buffer.shape[0]-1]
        buffer_crop : if True, assume that images in buffer need to be cropped to specific ROI
                      otherwise, assume that images in buffer are already cropped to specific ROI

        Raises IOError if the image is not in the file (and not in the buffer)
        """
        img_idx = int(img_idx)
        if (img_idx<0):
            img_idx += int(self.ImgNumber)
        idx_in_buffer = ValidateBufferIndex(img_idx, buffer, buf_indexes)
        if (idx_in_buffer is None):
            self._check_image_indexes(img_idx, img_idx)
        if (cropROI is None):
            if (idx_in_buffer is None):
                return self.GetStack(start_idx=img_idx, imgs_num=1).reshape(self.ImgHeight, self.ImgWidth)
            else:
                return buffer[idx_in_buffer]
        else:
            cropROI = self.ValidateROI(cropROI)
            if (idx_in_buffer is None):
                # the full-width rows of the ROI are read at once, then the columns of the ROI are selected
                roi = [int(v) for v in cropROI]
                res_arr = np.empty((roi[3], roi[2]), dtype=_native_dtype(self.PixelFormat, self.Endianness))
                return self._read_roi_into(img_idx, roi, res_arr)
            else:
                if (buffer_crop):
                    return buffer[idx_in_buffer][cropROI[1]:cropROI[1]+cropROI[3],cropROI[0]:cropROI[0]+cropROI[2]]
                else:
                    return buffer[idx_in_buffer]
    
    def GetStack(self, start_idx=0, imgs_num=-1):
        """Read contiguous image stack from MIfile
        WARNING: there is no control on eventual gap between images.
        unless you are sure that there is no gap, use MIfile.Read()
        
        Parameters
        ----------
        start_idx : index of the first image, 0-based
        imgs_num : number of images to read. If -1, read until the end of the file
                   (no image if start_idx is beyond it)

        Returns
        -------
        3D numpy array with shape [num_images , image_height (row number) , image_width (column number)]

        Raises IOError if some of the images are not in the file
        """
        start_idx, imgs_num = int(start_idx), int(imgs_num)
        if (imgs_num < 0):
            imgs_num = max(int(self.ImgNumber) - start_idx, 0)
        if (imgs_num == 0):
            return np.empty((0, self.ImgHeight, self.ImgWidth), dtype=_native_dtype(self.PixelFormat, self.Endianness))
        self._check_image_indexes(start_idx, start_idx + imgs_num - 1)
        res_arr = self._read_pixels(px_num=imgs_num * self.PxPerImg, seek_pos=self._get_offset(img_idx=start_idx))
        return res_arr.reshape(imgs_num, self.ImgHeight, self.ImgWidth)
    
    def zAverage(self, zRange=None, cropROI=None, memSave=False):
        """Calculate z average from MIfile stack
        
        Parameters
        ----------
        zRange : image index range, 0-based [minimum, maximum, step]
                if None, all images will be read
        cropROI : Region Of Interest to be read
                if None, full images will be read
        memSave : bool flag. If true, images will be read one by one to save memory
        
        Returns
        -------
        res_2D : 2D numpy array (float)
        """
        if memSave:
            self.OpenForReading()
            zRange = self.Validate_zRange(zRange)
            cropROI = self.ValidateROI(cropROI, replaceNone=True)
            z_list = list(range(*zRange))
            res2D = np.zeros([cropROI[3], cropROI[2]], dtype=float)
            for zidx in z_list:
                res2D = np.add(res2D, self.GetImage(zidx, cropROI))
            res2D = np.divide(res2D, len(z_list))
            return res2D
        else:
            return np.mean(self.Read(zRange, cropROI), axis=0)

    def GetTimetraces(self, pxLocs, zRange=None):
        """Returns z axis profile for a given set of pixels in the image
        
        Parameters
        ----------
        pxLocs : list of pixel locations, each location being a tuple (row, col)
        zRange : range of time (or z) slices to sample
        
        Returns
        -------
        If only one pixel was asked, single 1D array
        Otherwise, 2D array, one row per pixel

        Raises IOError if some of the images are not in the file, IndexError if a pixel is out of the image
        """
        # image indexes are checked before mapping the file
        list_z = np.asarray(self._image_range(self.Validate_zRange(zRange)), dtype=np.int64)
        if (type(pxLocs[0]) not in [list, tuple, np.ndarray]):
            pxLocs = [pxLocs]
        res = np.empty((len(pxLocs), len(list_z)))
        if len(list_z) > 0:
            # the file is mapped in memory: only the pages holding the requested pixels are read
            px_idx = self._pixel_index([loc[0] for loc in pxLocs], [loc[1] for loc in pxLocs])
            pixels = self._map_pixels()
            try:
                res[:] = pixels[list_z[:, None], px_idx[None, :]].T
            finally:
                # the file is released also after an error (on Windows, a mapped file cannot be
                # deleted or overwritten, and the traceback of the error would keep it mapped)
                del pixels
        if (len(pxLocs) == 1):
            return res.flatten()
        else:
            return res
    
    def Export(self, mi_filename, metadata_filename, zRange=None, cropROI=None):
        """Export a chunk of MIfile to a second file

        The exported file has no header and no gaps between images, and it is written with the byte order
        of this computer: its metadata have hdr_len = 0, gap_bytes = 0 and an empty endian. The keys that
        describe the source file only (filename, and stack_shape and idx_list of a merged file) are not exported.
        zRange and cropROI are validated (and the images read) before the output files are written.

        Parameters
        ----------
        mi_filename : filename of the exported MIfile
        metadata_filename : filename of the exported metadata
        zRange : range of images to be exported. if None, all images will be exported
        cropROI : ROI to be exported. if None, full images will be exported
        """
        mi_chunk = self.Read(zRange, cropROI)
        exp_meta = self.GetMetadata().copy()
        for key in ['filename', 'stack_shape', 'idx_list']:
            exp_meta.pop(key, None)
        exp_meta['hdr_len'] = 0
        exp_meta['gap_bytes'] = 0
        # the data are written with the byte order of this computer (see _write_array)
        exp_meta['endian'] = ''
        exp_meta['shape'] = list(mi_chunk.shape)
        if ('fps' in exp_meta):
            val_zRange = self.Validate_zRange(zRange)
            exp_meta['fps'] = float(exp_meta['fps']) * 1.0 / val_zRange[2]
        exp_config = cf.Config()
        exp_config.Import(exp_meta, section_name='MIfile')
        exp_config.Export(metadata_filename)
        # own file handle: the file handles of this MIfile are left as they are
        with open(mi_filename, 'wb') as fh:
            _write_array(fh, mi_chunk, self.PixelFormat, max_chunk_elems=self.MaxBufferSize)
        logger.debug('MIfile.Export: ndarray of shape ' + str(mi_chunk.shape) + ' read from MIfile ' + str(self.FileName) +
                     ' written to MIfile ' + str(mi_filename))

    def OpenForWriting(self, fName=None, WriteHeader=None, appendMode=False):
        """Open image for writing
        
        Parameters
        ----------
        fName : filename. If None, self.FileName will be used
        WriteHeader : list of dictionnaries each one with two entries: format and value
            if None, no header will be written (obsolete, for backward compatibility)
        """
        if (fName is None):
            fName = self.FileName
        if (not self.IsOpenWriting()):
            if appendMode:
                self.WriteFileHandle = open(fName, 'ab')
                logger.debug('MIfile ' + str(fName) + ' opened for appending')
            else:
                self.WriteFileHandle = open(fName, 'wb')
                logger.debug('MIfile ' + str(fName) + ' opened for writing')
            self.WritingFileName = fName
        else:
            logger.debug('MIfile ' + str(self.WritingFileName) + ' was already open')
        if (WriteHeader is not None):
            buf = bytes()
            for elem_hdr in WriteHeader:
                buf += struct.pack(elem_hdr['format'], elem_hdr['value'])
            self.WriteFileHandle.write(buf)
    
    def WriteData(self, data_arr, closeAfter=True, appendMode=False):
        """Write data to file

        Data are written in C order, cast to the pixel format of the MIfile (native byte order).
        The conversion is done in chunks of at most WRITE_CHUNK_BYTES bytes and MaxBufferSize elements,
        without full-size copies of data_arr

        Parameters
        ----------
        data_arr : array-like (e.g. 3D array [image, row, column])
        closeAfter : if True, close the file after writing (otherwise, flush it)
        appendMode : if the file is not open yet, open it for appending instead of overwriting it
        """
        data_arr = np.asarray(data_arr)
        # the file written is the one already open for writing, if any (see OpenForWriting())
        out_fname = self.WritingFileName if self.IsOpenWriting() else self.FileName
        sf.CheckCastOverflow(data_arr, _data_types[self.PixelFormat],
                             context='MIfile.WriteData({0}, px_format={1})'.format(os.path.basename(str(out_fname)), self.PixelFormat))
        self.OpenForWriting(appendMode=appendMode)
        out_fname = self.WritingFileName
        _write_array(self.WriteFileHandle, data_arr, self.PixelFormat, max_chunk_elems=self.MaxBufferSize)
        logger.debug('ndarray of shape ' + str(data_arr.shape) + ' successfully written to MIfile ' + str(out_fname))
        if (closeAfter):
            logger.debug('MIfile ' + str(out_fname) + ' closing after writing')
            self.Close(write=True, read=False)
        else:
            self.WriteFileHandle.flush()
            logger.debug('MIfile ' + str(out_fname) + ' flushing without closing after writing')

    def Close(self, read=True, write=True):
        if (write and self.WriteFileHandle is not None):
            logger.debug('MIfile closed writing file handle')
            self.WriteFileHandle.close()
            self.WriteFileHandle = None
            self.WritingFileName = None
        if (read and self.ReadFileHandle is not None):
            logger.debug('MIfile closed reading file handle')
            self.ReadFileHandle.close()
            self.ReadFileHandle = None
    
    def GetMetadata(self, section='MIfile'):
        """Returns dictionary with metadata
        """
        return self.MetaData.ToDict(section=section)
    
    def MetadataToDict(self, section=None):
        """Returns dictionary with metadata
        """
        return self.MetaData.ToDict(section=section)
    
    def IsOpenWriting(self):
        if (self.WriteFileHandle is None):
            return False
        else:
            return (not self.WriteFileHandle.closed)
    def IsOpenReading(self):
        if (self.ReadFileHandle is None):
            return False
        else:
            return (not self.ReadFileHandle.closed)
    def GetFilename(self, absPath=False):
        if absPath:
            return os.path.abspath(self.FileName)
        else:
            return self.FileName
    def ImageNumber(self):
        return int(self.ImgNumber)
    def ImageShape(self, indexing='ij'):
        if (indexing=='xy'):
            return [self.ImgWidth, self.ImgHeight]
        else:
            return [self.ImgHeight, self.ImgWidth]
    def ImageHeight(self):
        return self.ImgHeight
    def ImageWidth(self):
        return self.ImgWidth
    def CountBytes(self):
        n_img = int(self.ImgNumber)
        return int(self.hdrSize) + n_img * int(self.PxPerImg) * int(self.PixelDepth) + max(n_img - 1, 0) * int(self.gapBytes)
    def GetShape(self):
        return np.asarray(self.Shape.copy())
    def HeaderSize(self):
        return self.hdrSize
    def GetFPS(self):
        return float(self.FPS)
    def GetPixelSize(self):
        return float(self.PixelSize)
    def DataType(self):
        return self.PixelDataType
    def DataFormat(self):
        return self.PixelFormat
    def ValidateROI(self, ROI, replaceNone=False):
        return ValidateROI(ROI, self.ImageShape(), replaceNone)
    def Validate_zRange(self, zRange, replaceNone=True):
        return Validate_zRange(zRange, self.ImgNumber, replaceNone)
    def IsStack(self):
        return False
    
    def _load_metadata(self, meta_data):
        """Reads metadata file
        it also reads the default configuration file
        in case of duplicates, information from MetaDataFile is used
        
        Parameters
        ----------
        meta_data : dict or filename. If dict, its keys should be directly the metadata parameters
                    (ex: hdr_len, gap_bytes, shape, px_format, endian, ...)
        """
        if (type(meta_data) in [dict, collections.OrderedDict]):
            logger.debug('Now loading MIfile metadata (dict with ' + str(len(meta_data)) + ' keys)')
        else:
            logger.debug('Now loading MIfile metadata (from filename: ' + str(meta_data) + ')')
        default_settings = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'config', 'config_MIfile.ini')
        if os.path.isfile(default_settings):
            default_settings = [default_settings]
        else:
            logger.info('MIfile._load_metadata() : Default MI settings file ({0}) not found. Loading metadata with hard-coded defaults'.format(default_settings))
            default_settings = []
        self.MetaData = cf.LoadMetadata(meta_data, SectionName='MIfile', DefaultFiles=default_settings)
        if 'MIfile' not in self.MetaData.GetSections():
            logger.warning('No MIfile section found in MIfile metadata (available sections: ' + str(self.MetaData.GetSections()) + ')')
        else:
            logger.debug('Now loading MIfile.MetaData from Config object. Available sections: ' + str(self.MetaData.GetSections()))
        # Sizes are Python ints: offsets computed from them are exact whatever the size of the file,
        # and they print as plain numbers. Empty values are replaced by the defaults
        def _get_int(sect, key, default):
            val = self.MetaData.Get(sect, key, default, int)
            return default if val is None else val
        # maximum number of elements cast and written at once by WriteData()
        self.MaxBufferSize = int(_get_int('settings', 'max_buffer_size', 100000000))
        if (self.FileName is None):
            self.FileName = self.MetaData.Get('MIfile', 'filename', None)
            logger.info('MIfile.FileName updated to ' + str(self.FileName) + ' from metadata')
        self.hdrSize = int(_get_int('MIfile', 'hdr_len', 0))
        self.gapBytes = int(_get_int('MIfile', 'gap_bytes', 0))
        self.Shape = [int(v) for v in _get_int('MIfile', 'shape', [0,0,0])]
        self.ImgNumber = self.Shape[0]
        self.ImgHeight = self.Shape[1]
        self.ImgWidth = self.Shape[2]
        self.PxPerImg = self.ImgHeight * self.ImgWidth
        self.PixelFormat = self.MetaData.Get('MIfile', 'px_format', 'B', str)
        # 'endian = ' (empty, written by Export() and CoarseGrain()) is read as None: system default
        self.Endianness = self.MetaData.Get('MIfile', 'endian', '', str)
        if self.Endianness is None:
            self.Endianness = ''
        if self.Endianness not in ['', '>', '<']:
            logger.warning('MIfile endianness "' + str(self.Endianness) + '" not recognized: set to default')
            self.Endianness = ''
        self.PixelDepth = _data_depth[self.PixelFormat]
        self.PixelDataType = _data_types[self.PixelFormat]
        # Only for files that will be read, i.e. with existing data
        if self.FileName is not None and os.path.isfile(str(self.FileName)):
            _warn_integer_pixels(self.PixelFormat, stacklevel=5)
        self.FPS = self.MetaData.Get('MIfile', 'fps', 1.0, float)
        self.PixelSize = self.MetaData.Get('MIfile', 'px_size', 1.0, float)

    def _get_offset(self, img_idx=0, row_idx=0, col_idx=0):
        """Get byte offset for a given pixel in a given image
        
        Parameters
        ----------
        img_idx : image index (first image is #0)
        row_idx : row index (top row is #0)
        col_idx : column index (left column is #0)

        Returns
        -------
        offset in bytes from the beginning of the file (Python int: exact, whatever the size of the file)
        """
        img_idx = int(img_idx)
        return int(self.hdrSize) + (img_idx * int(self.PxPerImg) + int(row_idx) * int(self.ImgWidth) + int(col_idx)) * int(self.PixelDepth)\
               + img_idx * int(self.gapBytes)

    def _check_image_indexes(self, first, last):
        """Raises IOError if the images first to last (included) are not all in the file, i.e. in [0, ImageNumber())

        Without this check, a read beyond the last image could silently return other data, e.g. the images of
        the next MIfile in a merged file (see MIstack.LoadMergedFile())
        """
        first, last = int(first), int(last)
        if first < 0 or last >= int(self.ImgNumber):
            str_imgs = 'image ' + str(first) if first == last else 'images ' + str(first) + ' to ' + str(last)
            raise IOError('MI file read error: {0} out of range [0, {1}) in file {2}'.format(str_imgs, int(self.ImgNumber), self.FileName))

    def _image_range(self, zRange):
        """range of the indexes of the images selected by a validated zRange [start, stop, step]

        Raises IOError if some of them are not in the file (see _check_image_indexes). An empty range is valid
        """
        z_list = range(int(zRange[0]), int(zRange[1]), int(zRange[2]))
        if len(z_list) > 0:
            self._check_image_indexes(min(z_list[0], z_list[-1]), max(z_list[0], z_list[-1]))
        return z_list

    def _pixel_index(self, rows, cols):
        """Index of pixels (row, col) in a flattened image (row * ImageWidth() + col), as an int64 array

        Raises IndexError if a pixel is out of the image
        """
        rows, cols = np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
        height, width = int(self.ImgHeight), int(self.ImgWidth)
        if np.any((rows < 0) | (rows >= height) | (cols < 0) | (cols >= width)):
            raise IndexError('MIfile {0}: pixel locations out of the image ({1} rows x {2} columns)'.format(self.FileName, height, width))
        return rows * width + cols

    def _map_pixels(self, file_map=None):
        """Read-only array [image, pixel] (pixel = row * ImageWidth() + col) of the pixels of the file, mapped in memory

        Nothing is read until elements are accessed (e.g. by fancy indexing): then only the pages holding them are read.
        Header, gaps between images and endianness are taken into account. The file is released when the array
        (and every view of it) is deleted.

        Parameters
        ----------
        file_map : None, or np.memmap (uint8, read-only) of the whole file, e.g. to share one mapping between
                   the MIfiles of a stack saved in one merged file. If None, the file of this MIfile is mapped

        Returns
        -------
        2D array with shape [ImageNumber(), ImageHeight()*ImageWidth()] and the pixel dtype of the MIfile

        Raises IOError if the file is shorter than its metadata say
        """
        n_img, px_per_img, depth = int(self.ImgNumber), int(self.PxPerImg), int(self.PixelDepth)
        hdr, gap = int(self.hdrSize), int(self.gapBytes)
        img_stride = px_per_img * depth + gap
        needed = hdr + max(n_img * img_stride - gap, 0)
        fname = self.ReadingFileName if (self.IsOpenReading() and hasattr(self, 'ReadingFileName')) else self.FileName
        # the size is checked before mapping the file, and no reference to a mapping is left in this function
        # when raising: on Windows, a mapped file cannot be deleted or overwritten, and the traceback of
        # the error (e.g. kept by Jupyter) would keep it mapped
        file_size = os.path.getsize(fname) if file_map is None else int(file_map.size)
        if file_size < needed:
            file_map = None
            raise IOError('MI file read error: file {0} has {1} bytes, {2} expected'.format(fname, file_size, needed))
        if file_map is None:
            file_map = _map_file(fname)
        return np.ndarray(shape=(n_img, px_per_img), dtype=_native_dtype(self.PixelFormat, self.Endianness),
                          buffer=file_map, offset=hdr, strides=(img_stride, depth))

    def _read_pixels_into(self, out, seek_pos):
        """Read pixels from the file into the C-contiguous array out (as many as out.size), from offset seek_pos (bytes)"""
        seek_pos = int(seek_pos)
        if self.debugMode and not (seek_pos >= 0 and seek_pos < self.CountBytes()):
            raise IOError('Invalid seek posision: {0}'.format(seek_pos))
        self.ReadFileHandle.seek(seek_pos)
        bytes_to_read = out.size * int(self.PixelDepth)
        bytes_read = self.ReadFileHandle.readinto(memoryview(out).cast('B'))
        if bytes_read < bytes_to_read:
            raise IOError('MI file read error: EOF encountered when reading image stack starting from seek offset ' + str(seek_pos) +\
                          ': ' + str(bytes_read) + ' instead of ' + str(bytes_to_read) + ' bytes (' + str(out.size) +\
                          ' pixels) returned from file ' + str(self.ReadingFileName))
        return out

    def _read_pixels(self, px_num=1, seek_pos=None):
        """Read given number of contiguous pixels from MIfile
        
        Parameters
        ----------
        px_num :    number of pixels to read
        seek_pos : if None, start reading from current handle position
                   otherwise, offset position (in bytes) from beginning of file
        
        Returns
        -------
        1D numpy array of pixel values
        """
        # Read directly into an array with the native pixel type (e.g. uint8 for 8-bit images)
        res = np.empty(int(px_num), dtype=_native_dtype(self.PixelFormat, self.Endianness))
        if (seek_pos is None):
            seek_pos = self.ReadFileHandle.tell()
        return self._read_pixels_into(res, seek_pos)

    def _read_frame_rows(self, fh, img_idx, row0, nrows):
        """Read nrows full-width rows of one image, starting from row0, as a 2D array
 
        Thread-safe: uses the file handle fh passed as argument (opened by the caller
        in 'rb' mode), not the handles of the MIfile object. One single read call is
        done, and the buffer is converted with np.frombuffer (no struct.unpack)
        """
        img_idx, row0, nrows = int(img_idx), int(row0), int(nrows)
        px_num = nrows * int(self.ImgWidth)
        offset = int(self.hdrSize) + (img_idx * int(self.PxPerImg) + row0 * int(self.ImgWidth)) * int(self.PixelDepth) \
                 + img_idx * int(self.gapBytes)
        fh.seek(offset)
        bytes_to_read = px_num * int(self.PixelDepth)
        buf = fh.read(bytes_to_read)
        if len(buf) < bytes_to_read:
            raise IOError('MI file read error: EOF encountered when reading image #{0} (rows {1}-{2}): '
                          '{3} instead of {4} bytes returned from file {5}'.format(
                              img_idx, row0, row0 + nrows, len(buf), bytes_to_read, self.FileName))
        dt = np.dtype(self.PixelDataType).newbyteorder(self.Endianness if self.Endianness else '=')
        return np.frombuffer(buf, dtype=dt, count=px_num).reshape(nrows, int(self.ImgWidth))
 
    def CoarseGrain(self, bin_x=1, bin_y=None, bin_t=1, out_path=None, zRange=None, cropROI=None,
                    px_format='f', max_ram_gb=16.0, n_threads=None, log_every_nbins=1,
                    metadata_filename=None):
        """Coarse-grains the MIfile by averaging on bin_x * bin_y pixels and bin_t images
 
        Every output pixel (metapixel) is the average of the stored values over the
        bin_y*bin_x original pixels it covers and over bin_t consecutive time points
        (non-finite pixels are ignored).
        Images are loaded one by one, coarse-grained spatially with CoarseGrainFrame,
        and the results are accumulated over the bin_t images of each time bin. Time bins
        are independent, so they are split in chunks processed in parallel by n_threads
        threads (each with its own file handle); the chunks are combined at the end.
        The coarse-grained result (n_T x ny x nx) is kept in RAM (size is checked against
        max_ram_gb) and written to a new MIfile, whose metadata are exported to
        metadata_filename. The coarse-graining parameters are saved in a separate
        section of the metadata, called 'CoarseGrain'.
 
        If a bin is larger than the file dimension along that axis (ROI smaller than
        one metapixel, image range shorter than bin_t), a warning is logged and the bin
        size is reduced to the file dimension.
 
        Parameters
        ----------
        bin_x : number of adjacent pixels averaged along x (columns, image width). Default 1
        bin_y : number of adjacent pixels averaged along y (rows, image height).
                If None (default), bin_y=bin_x
                Pixels beyond the last complete metapixel on the right/bottom edge are discarded
        bin_t : number of consecutive images (time points) averaged together. Default 1
                The last incomplete bin is discarded
        out_path : filename of the coarse-grained MIfile to be written.
                   If None, it is generated from the filename of this MIfile
                   (<name>_cg<ext>)
        zRange : range of images (time points) to be coarse-grained, [min, max, step] or
                 [min, max]. If None, all images are used.
        cropROI : [topleftx, toplefty, width, height], restrict to a region of the image
        px_format : pixel format of the output (default 'f': 32-bit float)
                With integer formats, averages are rounded to the nearest integer
        max_ram_gb : raise MemoryError if the coarse-grained array is larger than this
        n_threads : number of threads. If None (default), os.cpu_count(). If 1, no threads are used
        log_every_nbins : log a debug message every log_every_nbins time bins completed.
                   If 0, progress messages are disabled
        metadata_filename : filename of the exported metadata. If None, it is generated from
                   out_path by removing the extension and adding _metadata.ini
                   (the default for MIfile objects)
 
        Returns
        -------
        MIfile object of the coarse-grained file (not opened), with shape (n_T, ny, nx),
        fps = fps/(bin_t*zStep), px_size = px_size*bin_x (if bin_x!=bin_y, px_size refers
        to the x direction). Section 'CoarseGrain' of its metadata contains: bin_x, bin_y,
        bin_t (after eventual adaptation), zRange, ROI and frame_centers (central time of each
        time bin, in original image units).
        """
        bin_x = int(bin_x)
        bin_y = bin_x if bin_y is None else int(bin_y)
        bin_t = int(bin_t)
        assert bin_x >= 1 and bin_y >= 1 and bin_t >= 1, 'bin_x, bin_y and bin_t must be positive integers'
 
        # ---- time axis ---------------------------------------------------------
        z0, z1, zs = [int(v) for v in self.Validate_zRange(zRange)]
        # IOError if some images are out of the file (frames are then read without further checks)
        z_list = list(self._image_range([z0, z1, zs]))
        n_times = len(z_list)
        if n_times == 0:
            raise ValueError('MIfile.CoarseGrain: no image in zRange ' + str([z0, z1, zs]))
        if bin_t > n_times:
            logger.warning('MIfile.CoarseGrain: selected range ({0} images) is shorter than bin_t={1}. '
                            'bin_t set to {0}'.format(n_times, bin_t))
            bin_t = n_times
        n_T = n_times // bin_t
        zr = [z0, z1, zs]
 
        # ---- space axes ----------------------------------------------------------
        roi = self.ValidateROI(None if cropROI is None else list(cropROI), replaceNone=True)
        x0, y0, w, h = [int(v) for v in roi]
        if bin_x > w:
            logger.warning('MIfile.CoarseGrain: ROI width ({0} px) is smaller than bin_x={1}. '
                            'bin_x set to {0}'.format(w, bin_x))
            bin_x = w
        if bin_y > h:
            logger.warning('MIfile.CoarseGrain: ROI height ({0} px) is smaller than bin_y={1}. '
                            'bin_y set to {0}'.format(h, bin_y))
            bin_y = h
        ny, nx = h // bin_y, w // bin_x
        if bin_x != bin_y:
            logger.warning('MIfile.CoarseGrain: bin_x != bin_y. Metadata px_size refers to the x direction')
        row_start, n_rows, col_start, n_cols = y0, ny * bin_y, x0, nx * bin_x
 
        out_dtype = _data_types[px_format]
        size_gb = float(n_T) * ny * nx * np.dtype(out_dtype).itemsize / 1024.0**3
        logger.debug('MIfile.CoarseGrain: output array [{0},{1},{2}], {3:.2f} GB'.format(n_T, ny, nx, size_gb))
        if size_gb > max_ram_gb:
            raise MemoryError('Coarse-grained array would be {0:.1f} GB > max_ram_gb={1}. '
                              'Increase the binning, or reduce zRange/cropROI'.format(size_gb, max_ram_gb))
 
        if out_path is None:
            base, ext = os.path.splitext(self.FileName)
            out_path = base + '_cg' + ext
        if metadata_filename is None:
            metadata_filename = os.path.splitext(out_path)[0] + '_metadata.ini'
 
        # ---- coarse-graining: chunks of time bins processed in parallel --------------
        if n_threads is None:
            n_threads = os.cpu_count() or 1
        n_threads = max(1, min(int(n_threads), n_T))
        # more chunks than threads, for better load balancing
        chunks = [c for c in np.array_split(np.arange(n_T), min(n_T, n_threads * 4)) if len(c) > 0]
 
        counter = {'done': 0}
        lock = threading.Lock()
 
        def _process_chunk(bins):
            res = np.empty((len(bins), ny, nx), dtype=np.float64)
            with open(self.FileName, 'rb') as fh:   # own file handle: thread-safe
                for k, b in enumerate(bins):
                    acc_sum = np.zeros((ny, nx))
                    acc_cnt = np.zeros((ny, nx))
                    for z in z_list[b * bin_t:(b + 1) * bin_t]:
                        rows = self._read_frame_rows(fh, z, row_start, n_rows)
                        s, c = CoarseGrainFrame(rows[:, col_start:col_start + n_cols], bin_x, bin_y,
                                                return_sum_count=True)
                        acc_sum += s
                        acc_cnt += c
                    with np.errstate(invalid='ignore', divide='ignore'):
                        res[k] = np.where(acc_cnt > 0, acc_sum / acc_cnt, np.nan)
                    if log_every_nbins > 0:
                        with lock:
                            counter['done'] += 1
                            if counter['done'] % log_every_nbins == 0:
                                logger.debug('MIfile.CoarseGrain: time bin {0}/{1} done'.format(counter['done'], n_T))
            return bins[0], res
 
        int_output = np.dtype(out_dtype).kind in 'iu'
        # NaN only for float outputs (no integer representation: NumPy warns when casting it)
        cg = np.zeros((n_T, ny, nx), dtype=out_dtype) if int_output else np.full((n_T, ny, nx), np.nan, dtype=out_dtype)
        overflow_reported = [False]

        def _store(b0, res):
            if int_output:
                # averages are rounded to the nearest integer (casting would truncate them). Values out of
                # the range of the output type are reported once (IntegerOverflowWarning), not by NumPy
                res = np.rint(res)
                if not overflow_reported[0]:
                    overflow_reported[0] = sf.CheckCastOverflow(res, out_dtype, stacklevel=5,
                                context='MIfile.CoarseGrain({0}, px_format={1})'.format(os.path.basename(str(out_path)), px_format))
                with np.errstate(over='ignore', invalid='ignore'):
                    cg[b0:b0 + len(res)] = res
            else:
                cg[b0:b0 + len(res)] = res

        if n_threads == 1:
            results = [_process_chunk(c) for c in chunks]
            for b0, res in results:
                _store(b0, res)
        else:
            with ThreadPoolExecutor(max_workers=n_threads) as ex:
                for b0, res in ex.map(_process_chunk, chunks):
                    _store(b0, res)   # combine chunks

        # ---- metadata (all within Config) and export --------------------------------
        out_config = cf.Config()
        out_config.Update(self.MetaData, section='MIfile')
        # keys that only describe this file (e.g. of an MIfile opened directly on a merged file) are not exported
        for key in ['filename', 'stack_shape', 'idx_list']:
            out_config.RemoveOption('MIfile', key)
        out_config.Update({'hdr_len': 0, 'gap_bytes': 0, 'endian': '',
                           'shape': [n_T, ny, nx],
                           'px_format': px_format,
                           'fps': self.GetFPS() / (bin_t * zs),
                           'px_size': self.GetPixelSize() * bin_x}, section='MIfile')
        out_config.AddSection('CoarseGrain',
                              {'bin_x': bin_x, 'bin_y': bin_y, 'bin_t': bin_t,
                               'zRange': zr, 'ROI': [x0, y0, w, h],
                               'frame_centers': [float(z0 + (j * bin_t + (bin_t - 1) / 2.0) * zs) for j in range(n_T)]})
        for fname in [out_path, metadata_filename]:
            out_dir = os.path.dirname(fname)
            if len(out_dir) > 0:
                os.makedirs(out_dir, exist_ok=True)
        out_config.Export(metadata_filename)
 
        out_mi = MIfile(out_path, metadata_filename)
        out_mi.WriteData(cg, closeAfter=True)
        logger.debug('MIfile.CoarseGrain: coarse-grained MIfile written to ' + str(out_path))
        return out_mi
 
