import os
import re
import time
import contextlib
import bisect
import inspect
import logging
import datetime
import math
import numpy as np
import collections
import collections.abc
import ast
import warnings
import importlib
from pathlib import Path

logger = logging.getLogger(__name__)


def ImportOptional(module, package, extra, feature):
    """Imports an optional dependency, with an informative error if it is not installed

    Optional packages are imported only by the functions that need them, so that
    the rest of DSH works (and imports silently) without them.

    Parameters
    ----------
    module :  str, module to import (e.g. 'skimage.transform')
    package : str, name of the package to install with pip (e.g. 'scikit-image')
    extra :   str, the optional dependency group of DSH that installs it (e.g. 'postproc'),
              see [project.optional-dependencies] in pyproject.toml
    feature : str, what needs the package (e.g. 'DLSfuncs.pseudo_contin()'), for the error message

    Returns
    -------
    the imported module

    Raises
    ------
    ImportError if the module cannot be imported
    """
    try:
        return importlib.import_module(module)
    except ImportError as err:
        raise ImportError('{0} needs the optional package {1}, which is not installed. '
                          'Install it with: pip install {1} (or install DSHpy with the "{2}" extra, '
                          'pip install "dshpy[{2}]")'.format(feature, package, extra)) from err


class IntegerOverflowWarning(RuntimeWarning):
    """Warns that integer (or reduced-precision) arithmetic or casting may overflow.

    MIfiles return pixels in their native type (e.g. uint8 for 8-bit images), and numpy
    integer arithmetic silently wraps around (e.g. np.uint8(200)*np.uint8(200) == 64).
    To silence these warnings:
        warnings.filterwarnings('ignore', category=DSH.SharedFunctions.IntegerOverflowWarning)
    """
    pass


def WarnOverflowRisk(msg, stacklevel=3):
    """Issue an IntegerOverflowWarning (by default pointing at the caller of the calling function)"""
    warnings.warn(msg, IntegerOverflowWarning, stacklevel=stacklevel)


def AsFloatIfInteger(arr, dtype=np.float64):
    """Returns arr cast to float if it has an integer or bool dtype, unchanged otherwise.

    Use it before squaring, multiplying or subtracting raw pixel data: native
    integer pixel types (e.g. uint8, uint16) silently wrap around on overflow.
    """
    arr = np.asarray(arr)
    if arr.dtype.kind in 'biu':
        return arr.astype(dtype)
    return arr


def CheckCastOverflow(data, target_dtype, context='', stacklevel=4):
    """Warns (IntegerOverflowWarning) if casting data to target_dtype would overflow.

    Integer targets: values outside the representable range wrap around, and NaN/inf
    have no integer representation. Float targets: finite values larger than the
    target maximum become inf. Nothing is checked if the cast is always safe.

    Returns True if a risk was detected, False otherwise.

    No full-size copy of data is made: the extrema are computed in chunks of at most
    CHECK_CHUNK_ELEMS elements (for float data, only the finite values are considered)
    """
    src = np.asarray(data)
    target = np.dtype(target_dtype)
    if src.size == 0 or target.kind == 'b' or np.can_cast(src.dtype, target, casting='safe'):
        return False
    prefix = (context + ': ') if context else ''
    if target.kind in 'iu' and src.dtype.kind in 'biuf':
        if src.dtype.kind == 'f':
            n_nonfinite = sum(chunk.size - np.count_nonzero(np.isfinite(chunk)) for chunk in _IterChunks(src))
            if n_nonfinite > 0:
                WarnOverflowRisk('{0}{1} NaN/inf values cast to integer type {2}: their stored value is undefined'.format(
                    prefix, n_nonfinite, target), stacklevel)
                return True
        info = np.iinfo(target)
        # Python scalars: exact comparisons. With NumPy 2, a NumPy float compared with a Python int converts
        # the int to the float type: np.float32(2**31) > 2147483647 is False (2147483647 becomes 2**31)
        mn, mx = np.min(src).item(), np.max(src).item()
        if mn < info.min or mx > info.max:
            WarnOverflowRisk('{0}values in range [{1}, {2}] do not fit in {3} (range [{4}, {5}]): '
                             'out-of-range values will wrap around'.format(prefix, mn, mx, target, info.min, info.max), stacklevel)
            return True
    elif target.kind == 'f' and src.dtype.kind in 'iuf':
        if src.dtype.kind == 'f':
            # largest absolute value among finite values (0 if there are none): max(max(src), -min(src)),
            # with initial=0, restricted to finite values
            zero = src.dtype.type(0)
            mx = max(max(np.max(chunk, where=np.isfinite(chunk), initial=zero), -np.min(chunk, where=np.isfinite(chunk), initial=zero))
                     for chunk in _IterChunks(src))
        else:
            # Python ints: no wrap-around (e.g. -np.min() of unsigned integers)
            mx = max(abs(int(np.max(src))), abs(int(np.min(src))))
        if mx > np.finfo(target).max:
            WarnOverflowRisk('{0}values up to {1} exceed the maximum of {2}: they will become inf'.format(
                prefix, mx, target), stacklevel)
            return True
    return False


# CheckCastOverflow() checks float arrays in chunks of at most this number of elements
CHECK_CHUNK_ELEMS = 2**24


def _IterChunks(arr, chunk_elems=None):
    """Iterates over chunks (views) of arr, of at most chunk_elems elements (default: CHECK_CHUNK_ELEMS)
    if arr is contiguous; otherwise, over chunks along the first axis (whole arr for 0D/1D arrays)"""
    if chunk_elems is None:
        chunk_elems = CHECK_CHUNK_ELEMS
    if arr.ndim == 0:
        yield arr.reshape(1)
    elif arr.flags.c_contiguous or arr.flags.f_contiguous:
        flat = arr.reshape(-1, order='C' if arr.flags.c_contiguous else 'F')
        for i in range(0, flat.size, chunk_elems):
            yield flat[i:i+chunk_elems]
    else:
        row_elems = max(1, arr[0].size if arr.shape[0] > 0 else 1)
        rows = max(1, chunk_elems // row_elems)
        for i in range(0, arr.shape[0], rows):
            yield arr[i:i+rows]
    

def AllIntInStr(my_string):
    arr_str = re.findall(r'\d+', my_string)
    res_int = []
    for item in arr_str:
        res_int.append(int(item))
    return res_int

def FirstIntInStr(my_string):
    arr = AllIntInStr(my_string)
    if (len(arr) > 0):
        return arr[0]
    else:
        return None

def LastIntInStr(my_string):
    arr = AllIntInStr(my_string)
    if (len(arr) > 0):
        return arr[len(arr)-1]
    else:
        return None
    
def AllFloatInStr(my_string):
    arr_str = re.findall(r"[-+]?\d*\.\d+|\d+", my_string)
    res_float = []
    for item in arr_str:
        res_float.append(float(item))
    return res_float

def FirstFloatInStr(my_string):
    arr = AllFloatInStr(my_string)
    if (len(arr) > 0):
        return arr[0]
    else:
        return None
    
def LastFloatInStr(my_string):
    arr = AllFloatInStr(my_string)
    if (len(arr) > 0):
        return arr[-1]
    else:
        return None
    
def BisectSorted(arr, x, lo=0, hi=None):
    if hi is None:
        # bisect.bisect only accepts hi=None from Python 3.10 on
        hi = len(arr)
    if arr[-1] > arr[0]:
        return bisect.bisect(arr, x, lo=lo, hi=hi)
    else:
        return BisectDescending(arr, x, lo=lo, hi=hi)

def BisectDescending(arr, x, lo=0, hi=None):
    """Find position where item x should be inserted in list a, 
    to keep it reverse-sorted assuming a is reverse-sorted.

    If x is already in a, insert it to the right of the rightmost x.

    Optional args lo (default 0) and hi (default len(a)) bound the
    slice of a to be searched.
    """
    if lo < 0:
        raise ValueError('lo must be non-negative')
    if hi is None:
        hi = len(arr)
    while lo < hi:
        mid = (lo+hi)//2
        if x > arr[mid]: hi = mid
        else: lo = mid+1
    return lo

def Decimate(arr, q, x=None, bin_spacing='lin', q_meaning='resc_f', xmin=None, xmax=None, return_opts=False):
    if q_meaning=='resc_f':
        nbins = int(np.ceil(len(arr)/q))
    elif q_meaning=='num':
        nbins = int(q)
    if nbins > 1:
        if x is None:
            x = np.arange(1, len(arr)+1)
        if xmin is None:
            xmin = np.min(x)
        if xmax is None:
            xmax = np.max(x)
        assert xmax > xmin, 'Maximum x value has to be larger than minimum'
        if bin_spacing=='lin':
            xbins = np.linspace(xmin, xmax, nbins+1, endpoint=True)
        elif bin_spacing=='log':
            assert xmin > 0, 'Minimum x value has to be strictly positive for log spacing'
            xbins = np.geomspace(xmin, xmax, nbins+1, endpoint=True)
        else:
            raise ValueError('Invalid spacing: "{0}"'.format(bin_spacing))
        bin_idx = np.digitize(x, xbins)
        res = np.array([np.nanmean(arr[bin_idx==i]) for i in range(len(xbins))])
        avg_x = 0.5*(xbins[1:]+xbins[:-1])
        if return_opts:
            num = np.array([np.count_nonzero(bin_idx==i) for i in range(len(xbins))])
        if return_opts:
            return avg_x, res[1:], {'bin_count': num, 'xbins': xbins, 'bin_idx': bin_idx}
        else:
            return avg_x, res[1:]
    else:
        return None
    
def ValidateRange(Range, MaxVal, MinVal=None, replaceNone=True):
    """ Validates a range of positive, integer quantities (Note: MaxVal must be positive!)
    
    Parameters
    ----------
    Range : input range. Can be one of the following:
            - None. In this case, it will be set to [MinVal, MaxVal, 1] unless replaceNone is False. In that case, it will remain None
            - A two-element list [test_min, test_max]
            - A three-element list [test_min, test_max, step]
    Function will:
    - set Range[0]=MinVal if MinVal is specified and test_min<MinVal
    - set Range[1]=MaxVal if test_max<0
    - set Range[2]=1 if missing

    Returns
    -------
    valid range, in the form [min, max, step]: a new list (Range is not modified, and can be a tuple)
    """
    if Range is None:
        if replaceNone:
            return [MinVal, MaxVal, 1]
        else:
            return None
    # a copy: the range given is never modified
    Range = list(Range)
    if MinVal is not None:
        if (Range[0] < MinVal):
            Range[0] = MinVal
    if (Range[1] < 0):
        Range[1] = MaxVal
    if (len(Range) < 3):
        Range.append(1)
    return Range

def PathJoinOrNone(root, folder):
    if (folder is None):
        return None
    else:
        return os.path.join(root, folder)

def AddSuffixToPath(fpath, suffix):
    path = Path(fpath)
    return path.with_name(path.stem + suffix + path.suffix)
    
def ReportCyclic(var, start_val=-np.pi, period=2*np.pi):
    """ Reports a given cyclic variable (e.g. an angle) 
    in the range [start_val, start_val+period)

    Parameters
    ----------
    var : float, array-like. Variable to be reported
    start_val : float, array-like. Minimum value the variable can take
    period : float, array-like. Winding period

    Returns
    -------
    reported variable
    """
    return np.add(np.mod(np.subtract(var, start_val), period), start_val)

def ReportAngle(angle, start_angle=-np.pi):
    return ReportCyclic(angle, start_val=start_angle, period=2*np.pi)

def StrParse(my_string, cast_type=None):
    """ Casts a string into the desired type, 
    taking care of lists, tuples, None values and dictionnaries
    
    Parameters
    ----------
    my_string : str, input string
    cast_type : data type. if None, just cast string into None, list, tuple or dict, if relevant
                If data type is specified (e.g. int, float, bool), variable 
                (or every element in variable, if applicable) will be cast to given type

    Returns
    -------
    res : list, tuple, dict or variable type depending on the input string and cast_type
    """

    if str(my_string).strip().lower() in ['none', '']:
        return None

    res = my_string

    if isinstance(res, str):
        res = res.strip()

        if (res.startswith('[') and res.endswith(']')) or (res.startswith('(') and res.endswith(')')) or (res.startswith('{') and res.endswith('}')):
            try:
                res = ast.literal_eval(res)
            except (ValueError, SyntaxError):
                # Handle space-separated values such as [15 16 17 18]
                content = res[1:-1].strip()
                res = content.split() if content else []

    if isinstance(res, list):
        if cast_type is not None:
            res = [
                [cast_type(x) for x in item]
                if isinstance(item, list)
                else cast_type(item)
                for item in res
            ]
        return res

    elif isinstance(res, tuple):
        if cast_type is not None:
            return tuple(cast_type(x) for x in res)
        return res

    elif cast_type is bool:
        if isinstance(res, bool):
            return res
        return str(res).strip().lower() in ['true', '1', 't', 'y', 'yes']

    elif cast_type is float:
        if isinstance(res, float):
            return res
        if str(res).strip().lower() == 'nan':
            return np.nan
        return float(res)

    elif cast_type is None:
        return res

    elif isinstance(res, cast_type):
        return res

    else:
        return cast_type(res)
        
def GetFilenameFromCompletePath(my_string):
    res = None
    if len(my_string)>0:
        split1 = my_string.split('\\')
        if len(split1)>0:
            split2 = split1[-1].split('/')
            if len(split2)>0:
                res = split2[-1]
    return res

def GetFolderFromCompletePath(my_string):
    return os.path.dirname(my_string)

def GetAbsolutePath(path, root_path=None):
    if os.path.isabs(path):
        return path
    else:
        if root_path is None:
            return os.path.abspath(path)
        else:
            return os.path.abspath(os.path.join(root_path, path))
            # for the relative path: relative_path = os.path.relpath(absolute_path, root_path)

def CheckCreateFolder(folderPath):
    if (os.path.isdir(folderPath)):
        return True
    else:
        os.makedirs(folderPath)
        logger.info("Created folder: {0}".format(folderPath))
        return False
    
def IsIterable(var):
    return isinstance(var, collections.abc.Iterable)

def IterableShape(var):
    if isinstance(var, np.ndarray):
        return np.prod(var.shape)
    else:
        res = 1
        cur_slice = var
        while(IsIterable(cur_slice)):
            res *= len(cur_slice)
            cur_slice = cur_slice[0]
        return res
    
def UpdateDict(dict_orig, dict_update):
    if dict_orig is None:
        return dict_update
    else:
        if dict_update is not None:
            for k, v in dict_update.items():
                if isinstance(v, collections.abc.Mapping):
                    dict_orig[k] = UpdateDict(dict_orig.get(k, {}), v)
                else:
                    dict_orig[k] = v
        return dict_orig

def CheckIterableVariable(var, n_dim, force_length=True, cast_type=None):
    """ Checks if a variable is an iterable with given dimensions (n_dim). 
    If so, returns the variable itself. Otherwise, returns a list of 
    the variable replicated n_dim times
    if cast_type is not None, variable will be cast into cast_type before being replicated
    """
    
    assert n_dim > 0, 'Number of dimensions must be strictly positive'
    
    if IsIterable(var):
        if force_length==True and len(var)!=n_dim:
            if cast_type is None:
                return [var] * n_dim
            else:
                return [cast_type(var)] * n_dim
        else:
            return var
    else:
        if cast_type is None:
            return [var] * n_dim
        else:
            return [cast_type(var)] * n_dim

'''
Sort: None not to sort, or: 'ASC' | 'DESC' to sort output list ascending | descending
'''
def FilterStringList(my_list, Prefix='', Ext='', Step=-1, FilterString='', ExcludeStrings=[], Verbose=0, Sort=None):
    if Verbose>0:
        print('before filter: {0} files'.format(len(my_list)))
    if (len(Prefix) > 0):
        my_list = [i for i in my_list if str(i).find(Prefix) == 0]
    if (len(Ext) > 0):
        my_list = [i for i in my_list if i[-len(Ext):] == Ext]
    if (len(FilterString) > 0):
        my_list = [i for i in my_list if FilterString in i]
    if (len(ExcludeStrings) > 0):
        for excl_str in ExcludeStrings:
            my_list = [i for i in my_list if excl_str not in i]
    if Verbose>0:
        print('after filter: {0} files'.format(len(my_list)))
    if (Sort=='ASC' or Sort=='asc'):
        my_list.sort(reverse=False)
    elif (Sort=='DESC' or Sort=='desc'):
        my_list.sort(reverse=True)
    if (Step > 0):
        resList = []
        for idx in range(len(my_list)):
            if (idx % Step == 0):
                resList.append(my_list[idx])
        return resList
    else:
        return my_list
    
def FindFileNames(FolderPath, Prefix='', Ext='', Step=-1, FilterString='', ExcludeStrings=[], Verbose=0, AppendFolder=False, Sort=None):
    if Verbose>0:
        print('Sarching {0}{1}*{2}'.format(FolderPath, Prefix, Ext))
    FilenameList = []
    for (dirpath, dirnames, filenames) in os.walk(FolderPath):
        FilenameList.extend(filenames)
        break
    FilenameList = FilterStringList(FilenameList, Prefix=Prefix, Ext=Ext, Step=Step, FilterString=FilterString,\
                            ExcludeStrings=ExcludeStrings, Verbose=Verbose, Sort=Sort)
    if AppendFolder:
        for i in range(len(FilenameList)):
            FilenameList[i] = os.path.join(FolderPath, FilenameList[i])
    return FilenameList

"""
FirstLevelOnly: if True, only returns immediate subdirectories, otherwise returns every directory right down the tree
Returns: list with complete paths of each subdirectory
"""
def FindSubfolders(FolderPath, FirstLevelOnly=True, Prefix='', Step=-1, FilterString='', ExcludeStrings=[], Verbose=0, Sort=None):
    if FirstLevelOnly:
        if (Prefix == ''):
            reslist = [os.path.join(FolderPath, o) for o in os.listdir(FolderPath) if os.path.isdir(os.path.join(FolderPath,o))]
        else:
            reslist = [os.path.join(FolderPath, o) for o in os.listdir(FolderPath) if (os.path.isdir(os.path.join(FolderPath,o)) and o[:len(Prefix)]==Prefix)]
    else:
        reslist = [x[0] for x in os.walk(FolderPath)]
    return FilterStringList(reslist, Prefix='', Ext='', Step=Step, FilterString=FilterString, ExcludeStrings=ExcludeStrings, Verbose=Verbose, Sort=Sort)
    
"""
FilenameList:    list of filenames
index_pos:       index of the desired integer in the list of integer found in each string
"""
def ExtractIndexFromStrings(StringList, index_pos=0, index_notfound=-1, step=1):
    res = []
    if step!=1:
        StringList = StringList[::step]
    for cur_name in StringList:
        allInts = AllIntInStr(cur_name)
        if (len(allInts) > 0):
            try:
                val = allInts[index_pos]
                res.append(val)
            except:
                res.append(index_notfound)
        else:
            res.append(index_notfound)
    return res

def filter_kwdict_keylist(my_dict, keylist):
    return {k: v for k, v in my_dict.items() if k in keylist}

def filter_kwdict_funcparams(my_dict, my_func):
    return filter_kwdict_keylist(my_dict, [p.name for p in inspect.signature(my_func).parameters.values()])

def LockAcquire(lock):
    if (lock is not None): 
        lock.acquire()

def LockRelease(lock):
    if (lock is not None): 
        lock.release()

def LockPrint(strOut, lock, silent=False):
    if not silent:
        if (lock is not None): 
            lock.acquire()
            print(strOut)
            lock.release()
        else:
            print(strOut)

def LogWrite(strOut, fLog=None, logLevel=None, lock=None, flushAfter=True, silent=True, add_prefix='\n'):
    """
    Log a message
    
    Parameters
    ----------
    strOut :    string, message to be logged
    fLog :      None or handle to text file to write the message with add_prefix prepended
    logLevel :  None or int. If not None, it specifies the logging level for python standard logging console
                Default values are: 
                    logging.NOTSET   = 0
                    logging.DEBUG    = 10
                    logging.INFO     = 20
                    logging.WARN     = 30
                    logging.ERROR    = 40
                    logging.CRITICAL = 50
                if None, no message will be logged
    lock :      None or lock to avoid simultaneous writing to file
    flushAfter: bool. If True, flush the text file after logging
    silent :    bool. If True, print the message to standard print output
    """
    if fLog is not None:
        LockAcquire(lock)
        fLog.write(add_prefix + strOut)
        if flushAfter:
            fLog.flush()
        LockRelease(lock)
    if logLevel is not None:
        logger.log(logLevel, strOut)
    LockPrint(strOut, lock, silent)

def TimeStr(fmt="%H:%M:%S"):
    return NowToStr(fmt=fmt)

def NowToStr(fmt="%m/%d/%Y, %H:%M:%S"):
    return datetime.datetime.now().strftime(fmt)

# Name of the log of the analysis steps run in an output folder (see LogAnalysisStep)
ANALYSIS_LOG_FNAME = 'analysis_log.txt'

def _LogValueStr(value, max_items=8):
    """Short string for a parameter value in the analysis log: long lists are abbreviated"""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)) and len(value) > max_items:
        return '[{0}, {1}, {2}, ..., {3}] ({4} values)'.format(value[0], value[1], value[2], value[-1], len(value))
    return str(value)

def _OneLine(text):
    """str(text) on one line: line breaks are replaced by spaces"""
    return ' '.join(str(text).splitlines())

def WriteAnalysisLog(folder, step, status, message=''):
    """Appends one line to the analysis log (analysis_log.txt) of a folder, which is created if needed

    The log is written on a best-effort basis: if it cannot be written (e.g. read-only folder or file),
    a warning is logged (logging) and nothing is raised, so that the log never changes the outcome of an analysis.
    Line breaks in step, status and message are replaced by spaces: one line per entry.

    Parameters
    ----------
    folder : output folder of the analysis ('' for the current folder)
    step : name of the analysis step (e.g. 'CorrMaps.Compute')
    status : 'started', 'completed', 'failed', 'note', ...
    message : text written after the status

    Returns
    -------
    True if the line was written, False otherwise
    """
    if folder == '':
        folder = '.'
    line = '{0}  {1:<28s} {2:<10s} {3}'.format(NowToStr('%Y-%m-%d %H:%M:%S'), _OneLine(step), _OneLine(status), _OneLine(message)).rstrip()
    fname = os.path.join(folder, ANALYSIS_LOG_FNAME)
    try:
        CheckCreateFolder(folder)
        with open(fname, 'a', encoding='utf-8') as fh:
            fh.write(line + '\n')
    except OSError as err:
        logger.warning('Analysis log {0} could not be written ({1}: {2}). Entry not logged: {3}'.format(fname, type(err).__name__, err, line))
        return False
    return True

class _AnalysisStep():
    """Analysis step being logged by LogAnalysisStep"""
    def __init__(self, folder, step):
        self.folder = folder
        self.step = step
        self.start_time = None
    def Note(self, message):
        """Writes a line about this step in the analysis log"""
        WriteAnalysisLog(self.folder, self.step, 'note', message)
    def Elapsed(self):
        """Seconds since the step started"""
        return time.time() - self.start_time

@contextlib.contextmanager
def LogAnalysisStep(folder, step, params=None):
    """Logs an analysis step in the analysis log of its output folder (analysis_log.txt), with its run time

    Writes one line when the step starts (with params), one when it ends (with the run time) or fails
    (with the error, which is raised again). Lines are appended: the file keeps the history of the folder.
    The log is written on a best-effort basis (see WriteAnalysisLog): if it cannot be written, a warning is
    logged, and neither the result of the step nor the error it raises change.

        with sf.LogAnalysisStep(out_folder, 'RateMaps.Compute', {'corr_model': 'strexp'}) as log_step:
            ...
            log_step.Note('pixel block 1 of 8: 10.2 s')

    Parameters
    ----------
    folder : output folder of the analysis (created if needed; '' for the current folder)
    step : name of the step, e.g. 'CorrMaps.Compute'
    params : None, or dict of the main parameters of the step, written on the first line
    """
    log_step = _AnalysisStep(folder, step)
    params_str = '' if params is None else ', '.join('{0}={1}'.format(k, _LogValueStr(v)) for k, v in params.items())
    WriteAnalysisLog(folder, step, 'started', params_str)
    log_step.start_time = time.time()
    try:
        yield log_step
    except BaseException as err:
        WriteAnalysisLog(folder, step, 'failed', 'after {0:.1f} s: {1}: {2}'.format(log_step.Elapsed(), type(err).__name__, err))
        raise
    WriteAnalysisLog(folder, step, 'completed', '{0:.1f} s'.format(log_step.Elapsed()))

def MoveListElement(lst, old_idx, new_idx):
    if (new_idx < 0):
        new_idx += len(lst)+1
    lst.insert(new_idx, lst.pop(old_idx))
    return lst

def IsWithinTolerance(t1, t2, tolerance, tolerance_isrelative):
    if tolerance_isrelative:
        return (np.abs(t2 - t1) < tolerance * 0.5 * np.abs(t2 + t1))
    else:
        return (np.abs(t2 - t1) < tolerance)

def AllWithinTolerance(t_arr, tolerance, tolerance_isrelative):
    max_dev = np.max(t_arr) - np.min(t_arr)
    if tolerance_isrelative:
        return (max_dev < tolerance * np.mean(t_arr))
    else:
        return (max_dev < tolerance)

def CheckLoadTxtUsecols(fpath, usecols=None, delimiter=None):
    with open(fpath, 'rb') as f:
        lines = [f.readline()]
    fshape = np.loadtxt(lines, delimiter=delimiter).shape
    if (len(fshape) < 2):
        return False
    elif (fshape[1] <= np.max(usecols)):
        return False

def CountFileLines(fname):
    with open(fname) as f:
        for i, _ in enumerate(f):
            pass
    return i + 1

def CountFileColumns(fpath, delimiter=None, singlerow=True, row_index=0):
    if singlerow:
        with open(fpath, 'r') as f:
            for i, line in enumerate(f):
                if i==row_index:
                    break
        num_cols = len(line.split(delimiter))
        if i != row_index and row_index > 0:
            logger.warning('DSH.SharedFunctions.CountFileColumns WARNING: row index {0} not found in file {1} ({2} lines). Counting {3} columns in last line.'.format(row_index, fpath, i+1, num_cols))
        return num_cols
    else:
        return np.loadtxt(fpath, delimiter=delimiter, ndmin=2).shape[1]

    
"""
Function parameters:
   - time_per_pair:    Time duration of an image pair, in microseconds
   - delays_per_decade:Number of delays per decade
   - minimum_delay:    Minimum lag, in microseconds
   - cycle_duration:   Duration of an entire cycle, in microseconds.
                       Set it to None to automatically calculate it:
                       it will be num_delays*time_per_pair+start_time
   - start_time:       Delay in microseconds between the beginning
                       of the cycle and the first image
   - verbose:          If True:  prints detailed output
                       If False: only prints critical error notifications
Generates a TimePulses file, formatted as follows:
    - First line: number n_cycle of pulses per cycle
    - 2-nd to (n_cycle+1)-th line: the n_cycle pulse starting time (usec), one per line
    - (n_cycle+2)-th line: cycle duration (must be larger than the n_cycle-th pulse starting time
    - Optional (only relevant if using the interlaced lin-log scheme):
      add 5 lines with recap of the parameters used to generate this file:
      time_per_pair,delays_per_decade,minimum_delay,exposure_time,use_shutter
Returns: None
"""

def SmartTimeSamplingSeries(minimum_delay, pair_duration, cycle_duration, num_points=None):
    '''
    Generates time series of acquisition for 'Smart time sampling' (STS) protocol
    
    Parameters
    ----------
    minimum_delay:    float, Minimum lag
    pair_duration:    float, Constant lag between pairs of datapoints. Equals the largest log-spaced, intra-pair delay
    cycle_duration:   int,   Number of log-spaced, intra-pair delays. 
                      Equals the number of image pairs forming the periodically repeated unit in the acquisition scheme
    num_points:       None or int. Total number of datapoints to generate. If None, it will be set to 2*cycle_duration
                      
    Returns
    -------
    time_series:      1D array, float. Time series of points spaced according to Smart Time Sampling algorithm
    '''
    
    assert pair_duration > minimum_delay, 'Pair duration ({0}) should be larger than minimum delay ({1})'.format(pair_duration, minimum_delay)
    delays = np.geomspace(minimum_delay, pair_duration, num=cycle_duration, endpoint=False)
    if num_points is None or num_points <= 0:
        num_points = 2*cycle_duration
    time_series = np.zeros(num_points, dtype=float)
    for i in range(num_points):
        if i % 2 == 0:
            time_series[i] = i * pair_duration / 2
        else:
            time_series[i] = time_series[i-1] + delays[((i-1) // 2) % len(delays)]
    return time_series

def ValidateAverageInterval(avg_interval, num_datapoints):
    '''
    Validates the averaged interval parameter used in AverageG2M1 and AverageCorrTimetrace functions
    
    Parameters
    ----------
    - avg_interval: None, int, single interval=[min_idx, max_idx, [step_idx=1]] or list of intervals [interval1, ..., intervalN]. 
                 if None or int<=0, result will be averaged on the entire stack
                 if int>0, resolve the average on consecutive chunks of avg_interval images each
                 if interval=[min_idx, max_idx, [step_idx=1]], average will be done in the specified interval
                 if [interval1, ..., intervalN], a list of intervals will be computed as above
    - num_datapoints: int. Number of datapoints
    
    Parameters
    ----------
    int_bounds: list of interval bounds [min_index, max_index]. In each interval, max_index > min_index
    '''
    if avg_interval is None:
        int_bounds = [[0, num_datapoints]]
    elif isinstance(avg_interval, collections.abc.Iterable):
        if len(avg_interval) > 0:
            if isinstance(avg_interval[0], collections.abc.Iterable):
                int_bounds = avg_interval
            else:
                int_bounds = [avg_interval]
            for i in range(len(int_bounds)):
                if int_bounds[i][1] <= int_bounds[i][0]:
                    logger.warning('ROIproc.ValidateAverageInterval(): bounds for interval must be strictly ascending. Empty interval generated.')
                    int_bounds[i][1] = int_bounds[i][0]
        else:
            int_bounds = [[0, num_datapoints]]
    else:
        if avg_interval<=0:
            int_bounds = [[0, num_datapoints]]
        else:
            int_bounds = []
            for i in range(int(math.ceil(num_datapoints*1.0/avg_interval))):
                if i*avg_interval>=num_datapoints:
                    logger.warning('SharedFunctions.ValidateAverageInterval inconsistency: interval {0}/{1} of size {2} exceeds series length {3}'.format(i, int(math.ceil(num_datapoints*1.0/avg_interval)), avg_interval, num_datapoints))
                else:
                    int_bounds.append([i*avg_interval, min((i+1)*avg_interval, num_datapoints)])
    
    for i in range(len(int_bounds)):
        int_bounds[i][0] = min(int_bounds[i][0], num_datapoints)
        int_bounds[i][1] = min(int_bounds[i][1], num_datapoints)
        if int_bounds[i][0] >= int_bounds[i][1]:
            logger.warning('SharedFunctions.ValidateAverageInterval WARNING: inconsistent {0}-th interval {1} with {2} datapoints'.format(i, int_bounds[i], num_datapoints))
        if len(int_bounds[i]) < 3:
            int_bounds[i].append(1)
    return int_bounds

def FindLags(series, lags_index, refs_index=None, subset_intervals=None, tolerance=1e-2, tolerance_isrelative=True, verbose=0):
    '''
    Find lags in physical units (e.g. seconds) given a list of time points (same physical units) and a list of lag indexes
    
    Parameters
    ----------
    series:           list of time points (float), not necessarily equally spaced
    lags_index:       list of lag indexes (int, >=0). WARNING: not yet compatible with negative lag indexes
    refs_index:       list of reference time indexes (int, >=0). If None (default), it will be set to [0,1,...,len(series)-1]
                      WARNING: refs_index needs to be in ascending order, needs to have no duplicated elements 
                               and all elements need to be in the [0,len(series)] interval
    subset_intervals: None or list of intervals [min_idx, max_idx, [step_idx=1]]. Eventually divide the analysis in intervals
                      If None, it will be set to the entire section
                
    Returns
    -------
    alllags:          2D list (float if series is float). One element per lagtime. Each element is the list of
                      time delays in physical units associated to that integer lagtime: alllags[i][j] = series[j+lag[i]] - series[j]
                      NOTE: len(alllags[i]) depends on i (no element is added to the list if j+lag[i] >= len(series))
    unique_laglist:   2D list. One element per interval to be analyzed. Element [i][j] is j-th lagtime of i-th analyzed subsection
    '''
    if refs_index is None:
        refs_index = np.arange(len(series), dtype=int)
    else:
        # Check that refs_index is sorted ASC, and that all elements in refs_index are in the [0,len(series)] interval
        assert (all(refs_index[i] < refs_index[i+1] for i in range(len(refs_index) - 1))), 'FindLags input error: refs_index needs to be sorted in ascending order'
        assert (refs_index[0] >= 0), 'FindLags input error: refs_index cannot have negative indexes'
        assert (refs_index[-1] < len(series)), 'FindLags input error: maximum value ({0}) exceeds length of time series ({1})'.format(refs_index[-1], len(series))
        
    subset_intervals = ValidateAverageInterval(subset_intervals, len(series))
    alllags = []
    for lidx in range(len(lags_index)):
        if (lags_index[lidx]==0):
            alllags.append(np.zeros_like(refs_index, dtype=float))
        elif (lags_index[lidx] < len(series)):
            tmp_append = []
            for tidx in range(len(refs_index)):
                if refs_index[tidx] + lags_index[lidx] < len(series):
                    tmp_append.append(series[refs_index[tidx] + lags_index[lidx]] - series[refs_index[tidx]])
                else:
                    break
            alllags.append(np.asarray(tmp_append))
        else:
            alllags.append([])
    unique_laglist = []
    if verbose:
        logger.debug('SharedFunctions.FindLags(): processing lags in time series ({0} time points, {1} reference times), specialized to {2} time windows: {3}'.format(len(series), len(refs_index), len(subset_intervals), subset_intervals))
    for tavgidx in range(len(subset_intervals)):
        cur_uniquelist = np.unique([alllags[i][j] for i in range(len(lags_index)) 
                                    for j in range(subset_intervals[tavgidx][0], min(subset_intervals[tavgidx][1], len(alllags[i])), subset_intervals[tavgidx][2])])
        cur_coarsenedlist = [cur_uniquelist[0]]
        for lidx in range(1, len(cur_uniquelist)):
            if not IsWithinTolerance(cur_uniquelist[lidx], cur_coarsenedlist[-1],
                                     tolerance=tolerance, tolerance_isrelative=tolerance_isrelative):
                cur_coarsenedlist.append(cur_uniquelist[lidx])
        unique_laglist.append(cur_coarsenedlist)
    return alllags, unique_laglist

def PixelCoordGrid(shape, extent=None, center=[0, 0], angle=0, coords='cartesian', indexing='xy'):
    '''Generates a grid of pixel coordinates
    
    Parameters
    ----------
    shape:  shape of the map [num_rows, num_cols].
    extent: extent of the mapping [x_left, x_right, y_bottom, y_top], 
            in physical units. They can be reversed (e.g. x2<x1)
            If None, it will be set to [0, shape[1], shape[0], 0]: the pixel in row i and column j
            then has coordinates x=j, y=i (the center of the top left pixel is [0, 0]).
            In general, pixel j has x = x_left + j*(x_right-x_left)/shape[1]
    center: center of the coordinate system, in physical units
    angle:  Eventually rotate the coordinate system by angle, in radians
            for cartesian coordinates:
            - 0 means (xt, xn)=(x, y)
            - pi/2 means (xt, xn)=(y, -x)
              (note: +y points downward if indexing='xy')
            for polar coordinates:
            - 0 means theta=0 along +x
            - pi/2 means theta=0 along +y
              (note: this means downwards if indexing='xy')
    coords: ['cartesian'|'polar'] to return [x,y] or [r,theta] respectively
    indexing: ['xy'|'ij'], numpy.meshgrid indexing method
    
    Returns
    -------
    _grid  : couple of 2D arrays with coordinates for each pixel
             (either [x, y] or [r, theta], with theta in [-pi, pi] range)
    '''
    
    # Note: matplotlib extent is [x_left, x_right, y_bottom, y_top], 
    # meshgrid extent is [x_left, x_right, y_top, y_bottom] if indexing='xy'
    if extent is None:
        x_left, x_right, y_bottom, y_top = 0, shape[1], shape[0], 0
    else:
        x_left, x_right, y_bottom, y_top = extent
    
    # Pixel coordinates in physical units: shape[1] pixels span the extent, so that the pixel pitch is
    # (x_right-x_left)/shape[1] (endpoint=False). With endpoint=True it was (x_right-x_left)/(shape[1]-1)
    _grid = np.meshgrid(np.linspace(x_left-center[0], x_right-center[0], shape[1], endpoint=False),\
                        np.linspace(y_top-center[1], y_bottom-center[1], shape[0], endpoint=False), indexing=indexing)
    
    if coords=='cartesian':    
        if (angle != 0):
            # Coordinatees in the rotated reference frame
            _xt, _xn = np.multiply(_grid[0], np.cos(angle)) - np.multiply(_grid[1], np.sin(angle)),\
                       np.multiply(_grid[1], np.cos(angle)) + np.multiply(_grid[0], np.sin(angle))
            return [_xt, _xn]
        else:
            return _grid
    elif coords=='polar':
        _theta = np.arctan2(_grid[1], _grid[0])-angle
        if (angle != 0):
            _theta = np.mod(_theta+np.pi, 2*np.pi)-np.pi
        _r = np.linalg.norm(_grid, axis=0)
        return [_r, _theta]
    else:
        raise ValueError('Unknown coordinate system ' + str(coords))
        
def IntLogSpace(num_points, ppd='auto', first_point=1, autoppd_maxval=None):
    assert num_points>0,         'Number of points in log-spacing series must be positive'
    assert first_point!=0,       'First point in log-spacing series cannot be zero'
    if ppd=='auto':
        if autoppd_maxval is None:
            raise ValueError('autoppd_maxval parameter must be set to optimize ppd')
        else:
            ppd = IntLogSpace_GetBestPPD(num_points, autoppd_maxval, first_point=first_point)
    else:
        if ppd <= 0:
            raise ValueError('Number of points per decade in log-spacing series must be positive')

    res = np.zeros(num_points, dtype=int)
    res[0] = first_point
    for i in range(1, num_points):
        res[i] = max(res[i-1]+1, int(first_point * 10**(i * 1.0 / ppd)))
    return res

def IntLogSpace_GetBestPPD(num_points, max_value, first_point=1):
    assert num_points>0,   'Number of points in log-spacing series must be positive'
    assert first_point!=0, 'First point in log-spacing series cannot be zero'
    assert max_value*first_point>0,    'First and last values in log-spacing series must have the same sign'
    
    guess_value = max(1, np.floor(num_points * 1.0 / (np.log10(max_value * 1.0 / first_point))))
    while IntLogSpace(num_points, guess_value, first_point)[-1] > max_value:
        guess_value = guess_value + 1
    return guess_value

def CheckEdgePosition(row, col, shape):
    return (row<=0 or row>=(shape[0]-1) or col<=0 or col>=(shape[1]-1))

def ReplaceEnvironmentVariables(input_string):
    """
    Replaces environment variables in the input string with their corresponding values.

    :param input_string: The string containing environment variables in the format %VARNAME%.
    :return: A string with environment variables replaced by their values.
    """
    # Regular expression to match %VARNAME% patterns
    env_var_pattern = re.compile(r"%([A-Z_][A-Z0-9_]*)%", re.IGNORECASE)

    def replacer(match):
        var_name = match.group(1)
        # Get the environment variable value, default to empty string if not found
        return os.environ.get(var_name, '')

    # Replace all matches in the input string
    return env_var_pattern.sub(replacer, input_string)

def StackArrayList(array_list, fill_val=np.nan, none_to_empty=True):
    max_len = np.max([len(x) for x in array_list if IsIterable(x)])
    res = np.ones((max_len, len(array_list)), dtype=float) * fill_val
    for i in range(len(array_list)):
        if array_list[i] is not None:
            if IsIterable(array_list[i]):
                res[:len(array_list[i]),i] = array_list[i]
            else:
                res[0,i] = array_list[i]
    return res