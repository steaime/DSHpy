"""DSHpy: analysis of Dynamic Speckle Holography (DSH) videos."""

__version__ = '1.2.1'

import logging
# Logger of the package, not the root logger: logging.debug() would call logging.basicConfig() on the root logger
logging.getLogger(__name__).debug('DSHpy version: ' + __version__)
