import sys
import os
import logging
from DSH import Config, MIfile, CorrMaps, RateMaps, RatioMaps, SharedFunctions, Kernel

logger = logging.getLogger(__name__)


def _load_kernel(kernel_specs):
    """Kernel object from the kernel_specs of the configuration file

    kernel_specs is a dict as written by Kernel.ToDict() (with 'shape'), or, as in the default
    configuration file, {'type':'Gauss', 'sigma':std_dev, 'cutoff':sigma_cutoff, 'padding':0/1}:
    the kernel then extends int(sigma*cutoff) pixels on each side of its center
    """
    kernel_specs = dict(kernel_specs)
    if 'shape' not in kernel_specs:
        half_size = int(float(kernel_specs['sigma']) * float(kernel_specs['cutoff']))
        kernel_specs['shape'] = [2*half_size+1, 2*half_size+1]
    return Kernel.Kernel(kernel_specs)


def _remove_log_handlers(root):
    """Removes all handlers of the root logger, closing the log files opened by _set_log_file()"""
    for h in root.handlers[:]:
        root.removeHandler(h)
        if getattr(h, '_dsh_cli_log', False):
            h.close()


def _set_log_file(folder, suffix=''):
    """Sends the log to DSH<suffix>.log in `folder`, in place of the handlers set before

    Same as logging.basicConfig(filename=..., force=True), which needs Python >= 3.8.
    Without force, basicConfig() does nothing once the root logger has a handler:
    the log of every folder analyzed went to the first one, or to no file at all
    if a module had already logged something.
    """
    root = logging.getLogger()
    _remove_log_handlers(root)
    SharedFunctions.CheckCreateFolder(folder)
    handler = logging.FileHandler(os.path.join(folder, 'DSH' + str(suffix) + '.log'))
    handler.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s:%(message)s'))
    handler._dsh_cli_log = True
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)


def main():
    """Command-line entry point (installed as `dsh-corrmaps`).

    Usage: dsh-corrmaps [config1.ini config2.ini ...] [-silent] [-skip_cmap] [-skip_rmap]
                        [-skip_displ] [-skip_grad] [-skip_ratio] [--log_suffix SUFFIX]
    -skip_cmap, -skip_rmap, -skip_displ, -skip_grad, -skip_ratio skip the correlation maps, the rate maps,
    the displacements, the gradients and the ratio maps. -skip_vmap (velocity maps, up to version 1.1)
    is a deprecated alias of -skip_rmap.
    Without configuration files, the default DSH/config/serial_corrmap_config.ini is used.
    The log of each analysis is written to DSH[SUFFIX].log in its output folder.
    When done, the root logger is restored as it was before the call.
    """
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    try:
        _run()
    finally:
        _remove_log_handlers(root)
        for h in handlers:
            root.addHandler(h)
        root.setLevel(level)


def _run():
    inp_fnames = []
    cmd_list = []
    g_params = {'log_suffix':''}
    param_kw = None
    for argidx in range(1, len(sys.argv)):
        # If it's something like -cmd, add it to the command list
        # Otherwise, assume it's the path of some input file to be read
        if (sys.argv[argidx][0] == '-'):
            # Special case: combinations like --param value
            if (sys.argv[argidx][:2] == '--'):
                param_kw = sys.argv[argidx][2:]
            else:
                param_kw = None
                cmd_list.append(sys.argv[argidx])
        else:
            if (param_kw is None):
                inp_fnames.append(sys.argv[argidx])
            else:
                g_params[param_kw] = sys.argv[argidx]
                param_kw = None
    if (len(inp_fnames)<=0):
        inp_fnames = [os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config', 'serial_corrmap_config.ini')]
    # -skip_vmap (velocity maps, up to version 1.1): deprecated alias of -skip_rmap
    if ('-skip_vmap' in cmd_list):
        if ('-silent' not in cmd_list):
            print('Warning: -skip_vmap is deprecated, use -skip_rmap')
        cmd_list.append('-skip_rmap')

    if ('-silent' not in cmd_list):
        print('\n\nBATCH CORRELATION MAP CALCULATOR\nWorking on {0} input files'.format(len(inp_fnames)))
    
    # Loop through all configuration files
    for cur_inp in inp_fnames:
        if ('-silent' not in cmd_list):
            print('Current input file: ' + str(cur_inp))
            
        # Read global section
        conf = Config.Config(cur_inp)
        num_proc = conf.Get('global', 'n_proc', 1, int)
        px_per_chunk = conf.Get('global', 'px_per_proc', None, int)
        kernel_specs = conf.Get('global', 'kernel_specs')
        lag_list = conf.Get('global', 'lag_list', [], int)
        froot = conf.Get('global', 'root', '')
        
        if ('-skip_cmap' not in cmd_list) or ('-skip_rmap' not in cmd_list) or ('-skip_displ' not in cmd_list) or ('-skip_grad' not in cmd_list):
            
            # Loop through all 'input_N' sections of the configuration file
            for cur_sec in conf.GetSections():
                if (cur_sec[:len('input_')]=='input_'):
                    
                    # Read current input section
                    mi_fname = os.path.join(froot, conf.Get(cur_sec, 'mi_file'))
                    if ('-silent' not in cmd_list):
                        print(' - ' + str(cur_sec) + ': working with ' + str(mi_fname) + '...')
                    meta_fname = os.path.join(froot, conf.Get(cur_sec, 'meta_file'))
                    out_folder = os.path.join(froot, conf.Get(cur_sec, 'out_folder'))
                    img_range = conf.Get(cur_sec, 'img_range', None, int)
                    crop_roi = conf.Get(cur_sec, 'crop_roi', None, int)
                    
                    _set_log_file(out_folder, g_params['log_suffix'])
                    logger.info('Now starting analysis in folder ' + str(out_folder))
                    
                    # Initialize image and correlation files
                    mi_file = MIfile.MIfile(mi_fname, meta_fname)
                    corr_maps = CorrMaps.CorrMaps(mi_file, out_folder, lag_list, _load_kernel(kernel_specs), img_range, crop_roi)
                    
                    # Calculate correlation maps
                    if ('-skip_cmap' not in cmd_list):
                        if ('-silent' not in cmd_list):
                            print('    - Computing correlation maps (multiprocess mode to be implemented)')
                        corr_maps.Compute(silent=True, return_maps=False)
                        
                    if (('-skip_rmap' not in cmd_list) or ('-skip_displ' not in cmd_list) or ('-skip_grad' not in cmd_list)):

                        # Options of the rate maps: section [ratemap_parameters]. Rate maps are saved with the correlation maps
                        rmap_kw = RateMaps._get_kw_from_config(conf, section='ratemap_parameters')
                        rmap_kw['out_folder'] = out_folder
                        rate_maps = RateMaps.RateMaps(corr_maps, **rmap_kw)

                    # Calculate rate maps
                    if ('-skip_rmap' not in cmd_list):

                        if (num_proc == 1):
                            if ('-silent' not in cmd_list):
                                print('    - Computing rate maps (single process)')
                            rate_maps.Compute()
                        else:
                            if ('-silent' not in cmd_list):
                                print('    - Computing rate maps (splitting computation in {0} processes)'.format(num_proc))
                            rate_maps.ComputeMultiproc(num_proc, px_per_chunk)
                        
                    if ('-skip_displ' not in cmd_list):
                        rate_maps.CalcDisplacements()
                        
                    if ('-skip_grad' not in cmd_list):
                        rate_maps.CalcGradients()                    
                    
                    if ('-silent' not in cmd_list):
                        print('   ...all done!')
    
                    # Free up memory
                    logger.info('Analysis in folder ' + str(out_folder) + ' completed. Freeing up memory and moving on...')
                    mi_file = None
                    corr_maps = None
                    rate_maps = None
        
        
        
        if ('-skip_ratio' not in cmd_list):

            # Read options of RatioMaps (ratio of two sets of correlation maps)
            ratiomap_kw = RatioMaps._get_kw_from_config(conf, section='ratiomap_parameters')

            # Loop through all 'ratio_N' sections of the configuration file
            for cur_sec in conf.GetSections():
                if (cur_sec[:len('ratio_')]=='ratio_'):

                    cur_outFolder = os.path.join(froot, conf.Get(cur_sec, 'out_folder'))
                    corr_folder_1 = os.path.join(froot, conf.Get(cur_sec, 'cmaps_1_folder'))
                    corr_folder_2 = os.path.join(froot, conf.Get(cur_sec, 'cmaps_2_folder'))

                    if ('-silent' not in cmd_list):
                        print(' - ' + str(cur_sec) + ': working in folder ' + str(cur_outFolder) + '...')

                    _set_log_file(cur_outFolder, g_params['log_suffix'])
                    logger.info('Correlation maps from folders ' + str(corr_folder_1) + ' and ' + str(corr_folder_2) +\
                                 ' processed to compute RatioMaps to be saved in folder ' + str(cur_outFolder))

                    # Initialize RatioMaps object
                    ratio_maps = RatioMaps.RatioMaps(CorrMaps.LoadFromConfig(os.path.join(corr_folder_1, RatioMaps.CORRMAPS_CONFIG_FNAME), outFolder=corr_folder_1),\
                                                     CorrMaps.LoadFromConfig(os.path.join(corr_folder_2, RatioMaps.CORRMAPS_CONFIG_FNAME), outFolder=corr_folder_2),\
                                                     cur_outFolder, **SharedFunctions.filter_kwdict_funcparams(ratiomap_kw, RatioMaps.RatioMaps.__init__))

                    logger.info('RatioMaps object initialized. Now computing maps')

                    ratio_maps.Compute()

                    if ('-silent' not in cmd_list):
                        print('   ...all done!')

                    logger.info('All RatioMaps saved to folder ' + str(cur_outFolder))
                    ratio_maps = None


if __name__ == '__main__':
    main()
