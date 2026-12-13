import os
import configparser
import collections
import logging
import numpy as np

from DSH import SharedFunctions as sf

logger = logging.getLogger(__name__)


def _to_builtin(value):
    """Recursively replaces NumPy scalars and arrays inside lists, tuples and dicts with built-in types
    """
    if isinstance(value, np.floating):
        # float(str()) keeps the short form of the original precision: float32(0.1) -> 0.1
        return float(str(value))
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _to_builtin(value[()])
        return [_to_builtin(v) for v in value]
    if isinstance(value, list):
        return [_to_builtin(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_to_builtin(v) for v in value)
    if isinstance(value, dict):
        return {_to_builtin(k): _to_builtin(v) for k, v in value.items()}
    return value


def _to_ini_str(value):
    """String representation of a value, to be stored in a configuration file

    str() of a container uses repr() of its items, and since NumPy 2.0 the repr of
    a NumPy scalar is e.g. 'np.int64(5)' instead of '5', which SharedFunctions.StrParse()
    cannot read back. NumPy items in containers are therefore converted to built-in types.
    NumPy arrays are written as lists: str() of an array separates its items with spaces and
    summarizes arrays of more than 1000 items with '...'.
    Values that are not containers are written with str(), as before.
    """
    if isinstance(value, (list, tuple, dict, np.ndarray)):
        return str(_to_builtin(value))
    return str(value)


def Duplicate(other_config):
    """ Creates a duplicate of a Config object
    """
    new_config = Config()
    new_config.Import(other_config.ToDict(section=None), section_name=None)
    return new_config

def ExportDict(dict_to_export, out_filename, section_name=None):
    """Exports dictionary to text file

    Parameters
    ----------
    dict_to_export : dictionary to be exported
    out_filename : full path of output file
    section_name : section name (string). Section to be used in Config.Import()
                   keys in dict_to_export will become options of section section_name
                   if None, keys in dict_config will be interpreted as section names
                            entries in dict_config must be dictionaries
                            (WARNING: section_name==None assumes nested dictionnary)
    """
    conf = Config()
    conf.Import(dict_to_export, section_name=section_name)
    conf.Export(out_filename)
    
def LoadMetadata(MetaData, SectionName=None, DefaultFiles=[]):
    return LoadConfig(MetaData, SectionName, DefaultFiles)
    
def LoadConfig(ConfigData, SectionName=None, DefaultFiles=[]):
    
    """Reads configuration file
    it also reads the default configuration file
    in case of duplicates, information from ConfigData is used
    
    Parameters
    ----------
    ConfigData : dict or filename
    SectionName : if ConfigData is a dictionnary, eventually load subsection of configuration parameters
                    if ConfigData is a filename, only load this section from the configuration file
    DefaultFiles : list of full path containing default configuration parameters
    
    Returns
    -------
    outConfig : Config object containing desired configuration data
    """
    if (type(ConfigData) in [dict, collections.OrderedDict]):
        logger.debug('Appending input dictionary to section ' + str(SectionName))
        outConfig = Config(None, defaultConfigFiles=DefaultFiles)
        outConfig.Import(ConfigData, section_name=SectionName)
    elif (type(ConfigData) in [str]):
        outConfig = Config(ConfigData, defaultConfigFiles=DefaultFiles, LoadSectionOnly=SectionName)
        logger.debug('Loading config file ' + str(ConfigData) + ' (' + str(outConfig.CountSections()) + 
                      ' sections, ' + str(outConfig.CountKeys()) + ' keys)')
    else:
        outConfig = Config(None, defaultConfigFiles=DefaultFiles)

        if (ConfigData is None):
            logger.warning('Config.LoadConfig() warning: input configuration data is None. Only default configuration parameters are loaded')
        else:
            # assume it is a Config object
            logger.debug('Config.LoadConfig() assuming that input is of Config type ({0} sections)'.format(ConfigData.CountSections()))
            outConfig.Import(ConfigData.ToDict(), section_name=SectionName)
    
    return outConfig

class Config():
    """Class that develops on configparser with customized methods"""
    
    def __init__(self, ConfigFile=None, defaultConfigFiles=[], LoadSectionOnly=None):
        """Initializes the configfile class
        
        Parameters
        ----------
        ConfigFile : filename of main configuration file
        defaultConfigFiles : list of filenames with default configurations
                        parameters not present in the main configuration file
                        will be loaded from the default configuration files
        LoadSectionOnly : string or None.
                        if not None, after reading the whole configuration, 
                        only retain the specified section
        """
        self.config = configparser.ConfigParser(allow_no_value=True)
        if defaultConfigFiles is None:
            defaultConfigFiles = []
        for conf_f in defaultConfigFiles:
            if (os.path.isfile(conf_f)):
                self.config.read(conf_f)
            else:
                raise IOError('Configuration file ' + str(conf_f) + ' not found')
        if (ConfigFile is not None):
            if (os.path.isfile(ConfigFile)):
                self.config.read(ConfigFile)
            else:
                raise IOError('Configuration file ' + str(ConfigFile) + ' not found')
        if LoadSectionOnly is not None:
            if (self.config.has_section(LoadSectionOnly)):
                tmp_config = configparser.ConfigParser(allow_no_value=True)
                tmp_config.read_dict({LoadSectionOnly:self.config._sections[LoadSectionOnly]})
                self.config = tmp_config
            else:
                raise IOError('Specified section ' + str(LoadSectionOnly) + ' not found in ' + str(self.config._sections.keys()))

    def __repr__(self):
        return '<Config class: %s sections, %s keys>' % (self.CountSections(), self.CountKeys())
    
    def __str__(self):
        str_res  = '\n|---------------|'
        str_res += '\n| Config class: |'
        str_res += '\n|---------------+---------------'
        str_res += '\n| Section count : ' + str(self.CountSections())
        str_res += '\n| Total keys    : ' + str(self.CountKeys())
        for sect_name in self.GetSections():
            sect_keys = self.config._sections[sect_name].keys()
            str_res += '\n| ' + str(sect_name).ljust(14) + ': <' + str(len(sect_keys)) + ' keys>'
            for cur_key in sect_keys:
                str_res += '\n| ' + ' '.ljust(16) + str(cur_key) + ' = ' + self.config._sections[sect_name][cur_key]
        str_res += '\n|---------------+---------------'
        return str_res
    
    def Import(self, dict_config, section_name='default'):
        """Imports all dictionary entries into a given section
        
        Parameters
        ----------
        dict_config : dictionary to be imported
        section_name : section name (string). 
                            keys in dict_config will become options of section section_name
                    if None, keys in dict_config will be interpreted as section names
                            entries in dict_config must be dictionaries
        """
        if (section_name is None):
            for key in dict_config.keys():
                if (type(dict_config[key]) in [dict, collections.OrderedDict]):
                    if (not self.config.has_section(key)):
                        self.config.add_section(key)
                    for subkey in dict_config[key].keys():
                        self.config.set(key, subkey, _to_ini_str(dict_config[key][subkey]))
                else:
                    logger.debug('Config.Import() skipping section {0} as it has no keys (value: {1})'.format(key, dict_config[key]))
        else:
            if (not self.config.has_section(section_name)):
                self.config.add_section(section_name)
            for key in dict_config.keys():
                self.config.set(section_name, key, _to_ini_str(dict_config[key]))
    
    def Export(self, configFile):
        """Export all entries in configuration file
        
        Parameters
        ----------
        configFile : full path of configuration file
        """
        cfgfile = open(configFile,'w')
        self.config.write(cfgfile)
        cfgfile.close()

    def Get(self, sect, key, default=None, cast_type=None, silent=True):
        """Gets configuration entry
        
        Parameters
        ----------
        sect : section name (string)
        key : key name (string)
        default : variable to be returned if section/key is not present
        cast_type : if not None, cast variable to type
                    default type is string
        silent : output default without printing any warning message
        
        Returns
        -------
        variable. Can be dictionary or list.
        """
        if (self.config.has_option(sect, key)):
            return sf.StrParse(self.config[sect][key], cast_type)
        else:
            if not silent:
                print('"' + key + '" not found in section "' + sect + '": default value ' + str(default) + ' returned.')
            return default
    
    def HasOption(self, sect, key):
        return self.config.has_option(sect, key)
    
    def HasSection(self, sect):
        return sect in self.config.sections()
    
    def GetSections(self):
        return self.config.sections()
    
    def Set(self, sect, key, value):
        """Add new key to section or set existing key value
        """
        self.config.set(sect, key, _to_ini_str(value))

    def RemoveOption(self, sect, key):
        """Remove a key from a section. Returns True if the key was there, False otherwise
        """
        if self.config.has_section(sect):
            return self.config.remove_option(sect, key)
        return False

    def ToDict(self, section=None):
        """Export to dictionary
        
        Parameters
        ----------
        section : section to export as a dictionary
                if None, export all sections
        example:
        if section==None, function will return
            {'section1' : {'elem1' : val1, 'elem2' : val2}, 'section2' : {...}, ...}
        if section=='section1', function will return
            {'elem1' : val1, 'elem2' : val2}
        """
        if (section is None):
            return dict(self.config._sections)
        else:
            if (self.config.has_section(section)):
                return dict(self.config._sections[section])
            else:
                logger.warning('Config.ToDict() warning: section "' + str(section) + 
                            '" not found in current configuration. Available sections are: ' + str(self.GetSections()))
                return {}
    
    def CountSections(self):
        return len(self.config.sections())

    def CountKeys(self):
        return np.sum([len(self.config._sections[s].keys()) for s in self.config.sections()])
    
    def GetKeys(self, Section=None):
        if Section is None:
            return [self.config._sections[s].keys() for s in self.config.sections()]
        elif self.HasSection(Section):
            return self.config._sections[Section].keys()
        else:
            return []

    def Update(self, other, section=None):
        """Updates configuration with the content of another Config object or of a dictionary
        Mirrors dict.update(): existing keys are overwritten, new keys (and new sections)
        are added, all other entries are left untouched.
        """
        if isinstance(other, Config):
            sections = other.GetSections() if section is None else [section]
            for sect_name in sections:
                if other.HasSection(sect_name):
                    self.Import(other.ToDict(section=sect_name), section_name=sect_name)
                else:
                    logger.warning('Config.Update(): section "' + str(sect_name) +
                                    '" not found in input Config. Available sections: ' + str(other.GetSections()))
        else:
            self.Import(other, section_name=section)

    def AddSection(self, section_name, section_dict, overwrite=False):
        """Adds a new section, importing all entries of a dictionary as its options
        """
        if self.config.has_section(section_name):
            if overwrite:
                self.config.remove_section(section_name)
            else:
                raise ValueError('Config.AddSection(): section "' + str(section_name) +
                                 '" already exists. Use Update() to modify it, or overwrite=True to replace it')
        self.config.add_section(section_name)
        for key in section_dict.keys():
            self.config.set(section_name, key, _to_ini_str(section_dict[key]))

    def RenameSection(self, SectionTo, SectionFrom=None):
        if SectionFrom is not None:
            if (self.config.has_section(SectionFrom)):

                if (SectionFrom == SectionTo):
                    logger.debug('Config.RenameSection(): starting and destination sections coincide ("' + str(SectionFrom) + '"). No renaming')
                else:
                    items = self.config.items(SectionFrom)
                    if (self.config.has_section(SectionTo)):
                        logger.warning('Config.RenameSection() warning: destination section "' + str(SectionTo) + 
                                '" already present in current configuration. No new section will be created, items will overwrite already existing ones')
                        logger.debug('Config.RenameSection() debug: available sections: ' + str(self.GetSections()))
                        warn_duplicate = True
                    else:
                        self.config.add_section(SectionTo)
                        warn_duplicate = False
                    for item in items:
                        if warn_duplicate:
                            if (self.HasOption(SectionTo, item[0])):
                                logger.warning('Config.RenameSection() warning: overwriting item "' + str(item[0]) + '" in destination section "' + str(SectionTo) + 
                                            '" from ' + str(self.Get(SectionTo, item[0])) + ' to ' + str(item[1]))
                        self.config.set(SectionTo, item[0], item[1])
                    self.config.remove_section(SectionFrom)

            else:
                logger.warning('Config.RenameSection() warning: section "' + str(SectionFrom) + 
                            '" not found in current configuration. Available sections are: ' + str(self.GetSections()))
