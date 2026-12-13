import os
import logging
import numpy as np
from DSH import SharedFunctions as sf   # <-- available on: https://github.com/steaime/DSHpy

logger = logging.getLogger(__name__)

# Decay rates (1/ms) of the distributions computed by pseudo_contin()
CONTIN_GAMMA = np.logspace(-4, 3, 300)


def get_fpath(froot, angle_idx, rep_idx, fname_pre='', fname_ext='.ASC'):
    return os.path.join(froot, fname_pre+str(angle_idx).zfill(4)+'_'+str(rep_idx).zfill(4)+fname_ext)

def browse_folder(froot, fname_pre='', fname_ext='.ASC'):
    corr_fnames = sf.FindFileNames(froot, Prefix=fname_pre, Ext=fname_ext, ExcludeStrings=['_averaged'], Sort='ASC')
    angle_id = [sf.AllIntInStr(f)[-2] for f in corr_fnames]
    unique_angleIDs = list(set(angle_id))
    unique_angleIDs.sort()
    nrep = np.max([sf.LastIntInStr(f) for f in corr_fnames])
    return corr_fnames, unique_angleIDs, nrep

def _read_numbers(line, delimiter='\t'):
    """Numbers of a line of an ALV file (list of float), or None if the line is not a row of at least 2 numbers"""
    str_split = line.strip().split(delimiter)
    if len(str_split) < 2:
        return None
    try:
        return [float(s.strip()) for s in str_split]
    except ValueError:
        return None

def read_file(fpath, skiplines=15, corr_hdr='"Correlation"', count_hdr='"Count Rate"', key_split=':', max_count=1000):
    """Reads an ALV correlator file (.ASC): metadata, correlation functions and count rates

    Plot the result with Plotter.DLSRawData()
    """
    res = {}
    #print(fpath)
    with open(fpath, encoding="latin-1") as f:
        for i in range(skiplines):
            temp_str = f.readline().strip()
        while (temp_str[:len(corr_hdr)]!=corr_hdr):
            str_split = temp_str.split(key_split)
            if (len(str_split)>1):
                temp_val = str_split[1].strip()
                try:
                    temp_val = float(temp_val)
                except:
                    pass
                res[str_split[0].strip()] = temp_val
            temp_str = f.readline().strip()
        res['theta'] = res['Angle [°]'] * np.pi/180.
        res['q'] = (4*np.pi*res['Refractive Index']/(1e-3*res['Wavelength [nm]']))*np.sin(res['theta']/2)
        # correlation functions: rows of numbers until the header of the count rates
        # (lines that are not rows of numbers, e.g. the blank line before the header, are skipped)
        corr_data = []
        temp_str = f.readline()
        while (temp_str != '' and temp_str.strip()[:len(count_hdr)]!=count_hdr):
            tmp_row = _read_numbers(temp_str)
            if tmp_row is not None:
                corr_data.append(tmp_row)
            elif temp_str.strip() != '':
                logger.debug('read_file: row not made of numbers, skipped: {0}'.format(temp_str.strip()))
            temp_str = f.readline()
        res['corr'] = np.asarray(corr_data)
        # count rates: rows of numbers after their header, until the first other line
        # (blank line, 'Monitor Diode'...) or the end of the file
        count_data = []
        while len(count_data)<max_count:
            tmp_row = _read_numbers(f.readline())
            if tmp_row is None:
                break
            count_data.append(tmp_row)
        res['count'] = np.asarray(count_data)
    return res

def merge_results(froot, fname_pre='', fname_ext='.ASC'):
    """Averages the correlation functions of all repetitions, for each angle in folder froot.

    Plot the result with Plotter.DLSCorrelations()
    """

    corr_fnames, unique_angleIDs, nrep = browse_folder(froot, fname_pre, fname_ext)

    dt, q, avg_corr, std_corr = [], [], [], []
    exptau, expfit_corr = [], []
    expfit_ylim = 0.7
    num_tau = -1

    for aid in unique_angleIDs:
        ccorr = []
        for i in range(nrep):
            if os.path.isfile(get_fpath(froot,aid,i+1, fname_pre, fname_ext)):
                cur_data = read_file(get_fpath(froot,aid,i+1, fname_pre, fname_ext))
                add = True
                if num_tau > 0:
                    if cur_data['corr'].shape[0] != num_tau:
                        logger.warning('File {0} is corrupted: correlation function has {1} points instead of {2}'.format(get_fpath(froot,aid,i+1, fname_pre, fname_ext), cur_data['corr'].shape[0], num_tau))
                        add = False
                else:
                    num_tau = cur_data['corr'].shape[0]
                    dt = cur_data['corr'][:,0]
                if add:
                    ccorr.append(cur_data['corr'][:,1])
                    ccorr.append(cur_data['corr'][:,2])
        q.append(cur_data['q'])
        cur_avg = np.mean(ccorr, axis=0)
        avg_corr.append(cur_avg)
        std_corr.append(np.std(ccorr, axis=0))

        expfit_select = np.where(cur_avg/cur_avg[0] > expfit_ylim)
        x_expfit = dt[expfit_select]
        y_expfit = np.log(cur_avg[expfit_select]/cur_avg[0])
        expfitp = np.polyfit(x_expfit, y_expfit, 1)
        expfit_corr.append(np.exp(np.poly1d(expfitp)(dt)))
        exptau.append(-2.0/expfitp[0])
        
    return {'tau': np.array(dt), 'q': np.array(q), 'avg_corr': np.array(avg_corr), 'std_corr': np.array(std_corr), 
            'exptau': np.array(exptau), 'expfit_corr': np.array(expfit_corr)}

def pseudo_contin(res):
    """CONTIN-like inversion of the correlation functions averaged by merge_results(): distribution of
    decay rates (CONTIN_GAMMA, in 1/ms), one per angle, by Laplace inversion regularized for smoothness.
    Plot the result with Plotter.DLSDistribution()
    """

    cp = sf.ImportOptional('cvxpy', 'cvxpy', 'dls', 'DLSfuncs.pseudo_contin()')
    Gamma = CONTIN_GAMMA # bins for decay rates (units of 1/ms)
    K = np.exp(-np.outer(res['tau'], Gamma)) # kernel matrix for discretized Laplace transform
    L = np.diff(np.eye(len(Gamma)), 2, axis=0) # smoothness operator
    alpha = 1e-2 # regularization parameter
    x = cp.Variable(len(Gamma), nonneg=True) # optimization variable

    Gamma_distr = []
    for i in range(len(res['avg_corr'])):
        objective = cp.Minimize(
            cp.sum_squares(K @ x - res['avg_corr'][i])
            + alpha * cp.sum_squares(L @ x)
        )

        problem = cp.Problem(objective)
        problem.solve()
        Gamma_distr.append(x.value)

    return Gamma_distr
