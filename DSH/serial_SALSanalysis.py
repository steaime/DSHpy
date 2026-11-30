import sys
import os
import shutil
import logging
from DSH import SALS as LS

logger = logging.getLogger(__name__)


def main():
    """Command-line entry point (installed as `dsh-sals`).

    Usage: dsh-sals config.ini [--debug]
    The log is written to serial_SALS[_NNNN].log in the current folder,
    and copied to the output folder when the analysis ends.
    Returns 0 on success, 1 if the configuration file is missing.
    """
    root = logging.getLogger()
    log_fname = 'serial_SALS.log'
    for i in range(10000):
        if os.path.isfile(log_fname):
            log_fname = 'serial_SALS_' + str(i).zfill(4) + '.log'
        else:
            break
    fhandler = logging.FileHandler(filename=log_fname, mode='w')
    formatter = logging.Formatter('%(asctime)s - %(name)s | %(levelname)s : %(message)s')
    fhandler.setFormatter(formatter)
    root.addHandler(fhandler)
    previous_level = root.level
    root.setLevel(logging.DEBUG)

    try:
        ConfigFile = None
        strerr = 'no error'
        if (len(sys.argv) > 1):
            tmp_config = str(sys.argv[1]).strip()
            if os.path.isfile(tmp_config):
                ConfigFile = tmp_config
            else:
                strerr = 'Configuration file read from command line (' + str(tmp_config) + ') not found'
        else:
            strerr = 'Configuration file needs to be specified in the command line'

        if "--debug" in sys.argv:
            debugMode = True
            logger.info('Debug mode activated from command line')
        else:
            debugMode = False

        if ConfigFile is not None:
            logger.info('Loading analysis parameters from file ' + str(ConfigFile))
            SALS_analyzer = LS.LoadFromConfig(ConfigFile, outputSubfolder=None, debugMode=debugMode)
            logger.info('Analysis ended')
            shutil.copyfile(log_fname, os.path.join(SALS_analyzer.LastSaveFolder, log_fname))
            return 0
        else:
            logger.error(strerr)
            print(strerr)
            return 1
    finally:
        root.removeHandler(fhandler)
        fhandler.close()
        root.setLevel(previous_level)


if __name__ == '__main__':
    sys.exit(main())
