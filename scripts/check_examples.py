"""The examples of the gallery and of pysdot, on the installed wheel: `LOOM_KERNELS=catalogue`, so that a kernel the wheel does not hold
is an error that names it ( `sdot.catalogue.examples`, for a shorter time than the build gave them ). Part of the `checks` of the release."""
import os
from pathlib import Path

os.environ[ "LOOM_DEVICE" ] = "cpu"        # the examples are collected on the CPU kernels ( `sdot.catalogue.examples` )

import sdot.catalogue as catalogue

catalogue.examples( root = Path( __file__ ).resolve().parents[ 1 ], seconds = catalogue.EXAMPLES_CHECK_SECONDS, strict = True )
