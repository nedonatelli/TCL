"""
Karney's geodesic algorithms, transcribed from the MATLAB Tracker Component
Library's ``directGeodeticProb`` and ``indirectGeodeticProb``.

The series coefficient tables are MATLAB's, extracted mechanically. One entry
differs: MATLAB's C1 table has 1/6553 for the epsilon^10 coefficient of the
second term, where Karney's series has 1/65536. The term is below double
precision for every terrestrial ellipsoid, so results are unaffected.

References
----------
- C. F. F. Karney, "Algorithms for geodesics," Journal of Geodesy, vol. 87,
  no. 1, pp. 43-55, Jan. 2013.
"""

import math
from functools import lru_cache
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

# Implementation detail of pytcl.navigation.geodesy; nothing is published.
__all__: list[str] = []

_A1 = np.array(
    [
        [1.0],
        [1 / 4],
        [1 / 64],
        [1 / 256],
        [25 / 16384],
        [49 / 65536],
    ]
)

_C1 = np.array(
    [
        [
            -1 / 2,
            -1 / 16,
            -1 / 48,
            -5 / 512,
            -7 / 1280,
            -7 / 2048,
            -33 / 14336,
            -429 / 262144,
            -715 / 589824,
            -2431 / 2621440,
        ],
        [
            3 / 16,
            1 / 32,
            3 / 256,
            3 / 512,
            7 / 2048,
            9 / 4096,
            99 / 65536,
            143 / 131072,
            0.0,
            0.0,
        ],
        [
            -1 / 32,
            -9 / 2048,
            -3 / 2048,
            -11 / 16384,
            -3 / 8192,
            -117 / 524288,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [19 / 2048, 7 / 4096, 17 / 24576, 3 / 8192, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-3 / 4096, 1 / 65536, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
)

_C1P = np.array(
    [
        [
            1 / 2,
            5 / 16,
            29 / 96,
            539 / 1536,
            3467 / 7680,
            38081 / 61440,
            459485 / 516096,
            109167851 / 82575360,
            83141299 / 41287680,
            9303339907 / 2972712960,
        ],
        [
            -9 / 32,
            -37 / 96,
            -75 / 128,
            -2391 / 2560,
            -28223 / 18432,
            -733437 / 286720,
            -709743 / 163840,
            -550835669 / 74317824,
            0.0,
            0.0,
        ],
        [
            205 / 1536,
            1335 / 4096,
            2901 / 4096,
            1082857 / 737280,
            1361343 / 458752,
            10820079 / 1835008,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            -4879 / 73728,
            -86171 / 368640,
            -443327 / 655360,
            -2722891 / 1548288,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [9039 / 327680, 4119073 / 28311552, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
)

_A2 = np.array(
    [
        [1.0],
        [-3 / 4],
        [-7 / 64],
        [-11 / 256],
        [-375 / 16384],
        [-931 / 65536],
    ]
)

_C2 = np.array(
    [
        [
            1 / 2,
            3 / 16,
            5 / 48,
            35 / 512,
            63 / 1280,
            77 / 2048,
            429 / 14336,
            6435 / 262144,
            12155 / 589824,
            46189 / 2621440,
        ],
        [
            1 / 16,
            1 / 32,
            5 / 256,
            7 / 512,
            21 / 2048,
            33 / 4096,
            429 / 65536,
            715 / 131072,
            0.0,
            0.0,
        ],
        [
            1 / 32,
            35 / 2048,
            23 / 2048,
            133 / 16384,
            51 / 8192,
            2607 / 524288,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [41 / 2048, 47 / 4096, 191 / 24576, 47 / 8192, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [59 / 4096, 557 / 65536, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
)

_A3N = np.array(
    [
        [
            1.0,
            -1 / 2,
            -1 / 4,
            -1 / 16,
            -3 / 64,
            -3 / 128,
            -5 / 256,
            -25 / 2048,
            -175 / 16384,
            -245 / 32768,
            -441 / 65536,
        ],
        [
            0.0,
            1 / 2,
            -1 / 8,
            -3 / 16,
            -1 / 32,
            -5 / 128,
            -15 / 1024,
            -35 / 2048,
            -35 / 4096,
            -315 / 32768,
            -735 / 131072,
        ],
        [
            0.0,
            0.0,
            3 / 8,
            -1 / 16,
            -5 / 32,
            -5 / 256,
            -35 / 1024,
            -21 / 2048,
            -63 / 4096,
            -105 / 16384,
            -1155 / 131072,
        ],
        [
            0.0,
            0.0,
            0.0,
            5 / 16,
            -5 / 128,
            -35 / 256,
            -7 / 512,
            -63 / 2048,
            -63 / 8192,
            -231 / 16384,
            -165 / 32768,
        ],
        [
            0.0,
            0.0,
            0.0,
            0.0,
            35 / 128,
            -7 / 256,
            -63 / 512,
            -21 / 2048,
            -231 / 8192,
            -99 / 16384,
            -429 / 32768,
        ],
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            63 / 256,
            -21 / 1024,
            -231 / 2048,
            -33 / 4096,
            -429 / 16384,
            -1287 / 262144,
        ],
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            231 / 1024,
            -33 / 2048,
            -429 / 4096,
            -429 / 65536,
            -6435 / 262144,
        ],
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            429 / 2048,
            -429 / 32768,
            -6435 / 65536,
            -715 / 131072,
        ],
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            6435 / 32768,
            -715 / 65536,
            -12155 / 131072,
        ],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 12155 / 65536, -2431 / 262144],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 46189 / 262144],
    ]
)

_C31N = np.array(
    [
        [
            1 / 4,
            1 / 8,
            3 / 64,
            5 / 128,
            3 / 128,
            21 / 1024,
            243 / 16384,
            435 / 32768,
            345 / 32768,
            2511 / 262144,
        ],
        [
            -1 / 4,
            0.0,
            3 / 64,
            1 / 64,
            11 / 512,
            5 / 512,
            189 / 16384,
            109 / 16384,
            953 / 131072,
            317 / 65536,
        ],
        [
            0.0,
            -1 / 8,
            -1 / 64,
            1 / 64,
            3 / 512,
            13 / 1024,
            83 / 16384,
            1 / 128,
            259 / 65536,
            1355 / 262144,
        ],
        [
            0.0,
            0.0,
            -5 / 64,
            -1 / 64,
            1 / 256,
            1 / 512,
            127 / 16384,
            45 / 16384,
            365 / 65536,
            165 / 65536,
        ],
        [
            0.0,
            0.0,
            0.0,
            -7 / 128,
            -7 / 512,
            -1 / 1024,
            3 / 16384,
            39 / 8192,
            95 / 65536,
            531 / 131072,
        ],
        [
            0.0,
            0.0,
            0.0,
            0.0,
            -21 / 512,
            -3 / 256,
            -51 / 16384,
            -11 / 16384,
            47 / 16384,
            89 / 131072,
        ],
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -33 / 1024,
            -165 / 16384,
            -33 / 8192,
            -143 / 131072,
            107 / 65536,
        ],
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -429 / 16384,
            -143 / 16384,
            -143 / 32768,
            -169 / 131072,
        ],
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -715 / 32768,
            -1001 / 131072,
            -1157 / 262144,
        ],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2431 / 131072, -221 / 32768],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -4199 / 262144],
    ]
)

_C32N = np.array(
    [
        [
            1 / 16,
            3 / 64,
            3 / 128,
            5 / 256,
            27 / 2048,
            187 / 16384,
            287 / 32768,
            255 / 32768,
            1675 / 262144,
        ],
        [
            -3 / 32,
            -1 / 32,
            1 / 128,
            1 / 256,
            69 / 8192,
            39 / 8192,
            47 / 8192,
            249 / 65536,
            2127 / 524288,
        ],
        [
            1 / 32,
            -3 / 64,
            -9 / 256,
            -1 / 128,
            -39 / 8192,
            31 / 16384,
            31 / 65536,
            43 / 16384,
            753 / 524288,
        ],
        [
            0.0,
            1 / 32,
            -3 / 128,
            -7 / 256,
            -47 / 4096,
            -63 / 8192,
            -3 / 2048,
            -119 / 65536,
            357 / 524288,
        ],
        [
            0.0,
            0.0,
            7 / 256,
            -3 / 256,
            -41 / 2048,
            -185 / 16384,
            -537 / 65536,
            -25 / 8192,
            -3109 / 1048576,
        ],
        [
            0.0,
            0.0,
            0.0,
            3 / 128,
            -45 / 8192,
            -119 / 8192,
            -41 / 4096,
            -507 / 65536,
            -3873 / 1048576,
        ],
        [
            0.0,
            0.0,
            0.0,
            0.0,
            165 / 8192,
            -33 / 16384,
            -693 / 65536,
            -35 / 4096,
            -1821 / 262144,
        ],
        [0.0, 0.0, 0.0, 0.0, 0.0, 143 / 8192, 0.0, -507 / 65536, -1885 / 262144],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1001 / 65536, 39 / 32768, -2977 / 524288],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 221 / 16384, 1989 / 1048576],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 12597 / 1048576],
    ]
)

_C33N = np.array(
    [
        [
            5 / 192,
            3 / 128,
            7 / 512,
            3 / 256,
            139 / 16384,
            243 / 32768,
            581 / 98304,
            1383 / 262144,
        ],
        [
            -3 / 64,
            -5 / 192,
            -1 / 384,
            -1 / 1024,
            143 / 49152,
            95 / 49152,
            377 / 131072,
            103 / 49152,
        ],
        [
            5 / 192,
            -1 / 64,
            -77 / 3072,
            -71 / 6144,
            -383 / 49152,
            -41 / 16384,
            -33 / 16384,
            -17 / 262144,
        ],
        [
            -1 / 192,
            5 / 192,
            5 / 3072,
            -47 / 3072,
            -179 / 16384,
            -147 / 16384,
            -907 / 196608,
            -127 / 32768,
        ],
        [
            0.0,
            -1 / 128,
            65 / 3072,
            9 / 1024,
            -121 / 16384,
            -389 / 49152,
            -515 / 65536,
            -3853 / 786432,
        ],
        [
            0.0,
            0.0,
            -9 / 1024,
            25 / 1536,
            547 / 49152,
            -109 / 49152,
            -1937 / 393216,
            -25 / 4096,
        ],
        [
            0.0,
            0.0,
            0.0,
            -55 / 6144,
            605 / 49152,
            557 / 49152,
            89 / 98304,
            -2011 / 786432,
        ],
        [0.0, 0.0, 0.0, 0.0, -143 / 16384, 455 / 49152, 2093 / 196608, 265 / 98304],
        [0.0, 0.0, 0.0, 0.0, 0.0, -273 / 32768, 455 / 65536, 1895 / 196608],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1547 / 196608, 85 / 16384],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -969 / 131072],
    ]
)

_C34N = np.array(
    [
        [
            7 / 512,
            7 / 512,
            9 / 1024,
            127 / 16384,
            193 / 32768,
            171 / 32768,
            1121 / 262144,
        ],
        [
            -7 / 256,
            -5 / 256,
            -43 / 8192,
            -23 / 8192,
            3 / 8192,
            25 / 65536,
            339 / 262144,
        ],
        [
            5 / 256,
            -7 / 2048,
            -129 / 8192,
            -165 / 16384,
            -505 / 65536,
            -259 / 65536,
            -801 / 262144,
        ],
        [
            -7 / 1024,
            9 / 512,
            39 / 4096,
            -47 / 8192,
            -227 / 32768,
            -471 / 65536,
            -2525 / 524288,
        ],
        [
            1 / 1024,
            -21 / 2048,
            91 / 8192,
            213 / 16384,
            75 / 65536,
            -351 / 131072,
            -2519 / 524288,
        ],
        [0.0, 1 / 512, -91 / 8192, 11 / 2048, 801 / 65536, 605 / 131072, 73 / 131072],
        [0.0, 0.0, 11 / 4096, -175 / 16384, 165 / 131072, 41 / 4096, 1539 / 262144],
        [0.0, 0.0, 0.0, 13 / 4096, -637 / 65536, -189 / 131072, 1989 / 262144],
        [0.0, 0.0, 0.0, 0.0, 455 / 131072, -1127 / 131072, -1633 / 524288],
        [0.0, 0.0, 0.0, 0.0, 0.0, 119 / 32768, -3927 / 524288],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 969 / 262144],
    ]
)

_C35N = np.array(
    [
        [21 / 2560, 9 / 1024, 99 / 16384, 179 / 32768, 141 / 32768, 1013 / 262144],
        [-9 / 512, -15 / 1024, -91 / 16384, -55 / 16384, -109 / 131072, -15 / 32768],
        [15 / 1024, 3 / 2048, -781 / 81920, -79 / 10240, -217 / 32768, -5399 / 1310720],
        [-7 / 1024, 57 / 5120, 883 / 81920, -27 / 81920, -219 / 65536, -199 / 40960],
        [9 / 5120, -5 / 512, 319 / 81920, 461 / 40960, 1559 / 327680, 1267 / 1310720],
        [-1 / 5120, 9 / 2560, -783 / 81920, -139 / 81920, 5431 / 655360, 1007 / 163840],
        [0.0, -1 / 2048, 387 / 81920, -65 / 8192, -203 / 40960, 6277 / 1310720],
        [0.0, 0.0, -13 / 16384, 441 / 81920, -1943 / 327680, -527 / 81920],
        [0.0, 0.0, 0.0, -35 / 32768, 369 / 65536, -659 / 163840],
        [0.0, 0.0, 0.0, 0.0, -85 / 65536, 459 / 81920],
        [0.0, 0.0, 0.0, 0.0, 0.0, -969 / 655360],
    ]
)

_C36N = np.array(
    [
        [11 / 2048, 99 / 16384, 143 / 32768, 33 / 8192, 1711 / 524288],
        [-99 / 8192, -275 / 24576, -253 / 49152, -221 / 65536, -4333 / 3145728],
        [275 / 24576, 55 / 16384, -1105 / 196608, -23 / 4096, -16885 / 3145728],
        [-77 / 12288, 167 / 24576, 481 / 49152, 457 / 196608, -1343 / 1572864],
        [9 / 4096, -407 / 49152, -73 / 196608, 267 / 32768, 17381 / 3145728],
        [-11 / 24576, 35 / 8192, -169 / 24576, -329 / 65536, 8519 / 2097152],
        [1 / 24576, -55 / 49152, 1067 / 196608, -69 / 16384, -42985 / 6291456],
        [0.0, 1 / 8192, -11 / 6144, 375 / 65536, -4885 / 3145728],
        [0.0, 0.0, 15 / 65536, -77 / 32768, 8549 / 1572864],
        [0.0, 0.0, 0.0, 17 / 49152, -5797 / 2097152],
        [0.0, 0.0, 0.0, 0.0, 969 / 2097152],
    ]
)

_C37N = np.array(
    [
        [429 / 114688, 143 / 32768, 429 / 131072, 403 / 131072],
        [-143 / 16384, -143 / 16384, -299 / 65536, -13 / 4096],
        [143 / 16384, 65 / 16384, -13 / 4096, -521 / 131072],
        [-91 / 16384, 65 / 16384, 269 / 32768, 393 / 114688],
        [39 / 16384, -109 / 16384, -601 / 229376, 1209 / 229376],
        [-11 / 16384, 507 / 114688, -989 / 229376, -11001 / 1835008],
        [13 / 114688, -27 / 16384, 9475 / 1835008, -3979 / 3670016],
        [-1 / 114688, 39 / 114688, -4667 / 1835008, 8821 / 1835008],
        [0.0, -1 / 32768, 1157 / 1835008, -833 / 262144],
        [0.0, 0.0, -17 / 262144, 429 / 458752],
        [0.0, 0.0, 0.0, -57 / 524288],
    ]
)

_C38N = np.array(
    [
        [715 / 262144, 429 / 131072, 663 / 262144],
        [-429 / 65536, -455 / 65536, -4173 / 1048576],
        [455 / 65536, 1053 / 262144, -1717 / 1048576],
        [-637 / 131072, 35 / 16384, 3485 / 524288],
        [315 / 131072, -1361 / 262144, -3825 / 1048576],
        [-55 / 65536, 69 / 16384, -9469 / 4194304],
        [13 / 65536, -2095 / 1048576, 18469 / 4194304],
        [-15 / 524288, 77 / 131072, -6137 / 2097152],
        [1 / 524288, -105 / 1048576, 4455 / 4194304],
        [0.0, 1 / 131072, -885 / 4194304],
        [0.0, 0.0, 19 / 1048576],
    ]
)

_C39N = np.array(
    [
        [2431 / 1179648, 663 / 262144],
        [-663 / 131072, -1105 / 196608],
        [1105 / 196608, 1003 / 262144],
        [-833 / 196608, 187 / 196608],
        [153 / 65536, -391 / 98304],
        [-187 / 196608, 1003 / 262144],
        [221 / 786432, -3425 / 1572864],
        [-15 / 262144, 1921 / 2359296],
        [17 / 2359296, -13 / 65536],
        [-1 / 2359296, 17 / 589824],
        [0.0, -1 / 524288],
    ]
)

_C310N = np.array(
    [
        [4199 / 2621440],
        [-4199 / 1048576],
        [4845 / 1048576],
        [-969 / 262144],
        [2907 / 1310720],
        [-10659 / 10485760],
        [741 / 2097152],
        [-95 / 1048576],
        [17 / 1048576],
        [-19 / 10485760],
        [1 / 10485760],
    ]
)


_TINY = math.sqrt(np.finfo(float).tiny)
_EPS = float(np.finfo(float).eps)

Coeffs = Tuple[float, ...]


def _columns(table: NDArray[np.floating]) -> Tuple[Coeffs, ...]:
    """Column j of a C1, C1' or C2 table, cut to the length MATLAB uses."""
    lengths = (5, 5, 4, 4, 3, 3, 2, 2, 1, 1)
    return tuple(tuple(table[:m, j].tolist()) for j, m in enumerate(lengths))


_A1_COLS = tuple(_A1[:, 0].tolist())
_C1_COLS = _columns(_C1)
_C1P_COLS = _columns(_C1P)
_A2_COLS = tuple(_A2[:, 0].tolist())
_C2_COLS = _columns(_C2)
_C3N = (_C31N, _C32N, _C33N, _C34N, _C35N, _C36N, _C37N, _C38N, _C39N, _C310N)


def _wrap_pi(x: float) -> float:
    if -math.pi <= x < math.pi:
        return x
    return float(np.mod(x + math.pi, 2 * math.pi) - math.pi)


def _div(x: float, y: float) -> float:
    """IEEE division (inf/nan instead of ZeroDivisionError), as MATLAB divides."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.float64(x) / np.float64(y))


def _poly_ascending(p: Coeffs, x: float) -> float:
    y = p[-1]
    for k in range(len(p) - 2, -1, -1):
        y = x * y + p[k]
    return y


def _sin_series(c: Coeffs, cos_x: float, sin_x: float) -> float:
    """Sum of c[k] * sin((k+1) x) by Clenshaw recursion, as evalSinCosSeries."""
    alpha = 2 * cos_x
    y2 = 0.0
    y1 = 0.0
    for k in range(len(c) - 1, 0, -1):
        y = alpha * y1 - y2 + c[k]
        y2 = y1
        y1 = y
    return -sin_x * y2 + 2 * sin_x * cos_x * y1 + sin_x * c[0]


def _series(columns: Tuple[Coeffs, ...], e: float, step: float) -> Coeffs:
    """Terms e^j * P_j(step) for j = 1..len(columns)."""
    out = []
    e_pow = 1.0
    for col in columns:
        e_pow = e_pow * e
        out.append(e_pow * _poly_ascending(col, step))
    return tuple(out)


def _a1_c1(e: float) -> Tuple[float, Coeffs]:
    e2 = e * e
    return _poly_ascending(_A1_COLS, e2) / (1 - e), _series(_C1_COLS, e, e2)


def _a2_c2(e: float) -> Tuple[float, Coeffs]:
    e2 = e * e
    return _poly_ascending(_A2_COLS, e2) / (1 + e), _series(_C2_COLS, e, e2)


@lru_cache(maxsize=8)
def _a3_c3_coeffs(n: float) -> Tuple[Coeffs, Tuple[Coeffs, ...]]:
    """MATLAB's computeA3C3Coeffs: the A3 and C3 polynomials in epsilon."""
    a3 = tuple(
        _poly_ascending(tuple(_A3N[:k, k - 1].tolist()), n) for k in range(1, 12)
    )
    c3 = tuple(
        tuple(
            _poly_ascending(tuple(table[: k + j, k - 1].tolist()), n)
            for k in range(1, 12 - j)
        )
        for j, table in enumerate(_C3N, start=1)
    )
    return a3, c3


def _a3_c3(
    a3_coeffs: Coeffs, c3_coeffs: Tuple[Coeffs, ...], e: float
) -> Tuple[float, Coeffs]:
    return _poly_ascending(a3_coeffs, e), _series(c3_coeffs, e, e)


def direct(
    lat1: float, lon1: float, az1: float, s12: float, a: float, f: float
) -> Tuple[float, float, float]:
    """Karney's direct geodesic solution, transcribed from MATLAB's
    ``directGeodeticProb``. Returns ``(lat2, lon2, az2)``."""
    b = a * (1 - f)
    n = f / (2 - f)
    a3_coeffs, c3_coeffs = _a3_c3_coeffs(n)
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)

    sin_a1 = math.sin(az1)
    cos_a1 = math.cos(az1)
    sin_b1 = (1 - f) * math.sin(lat1)
    cos_b1 = max(_TINY, math.cos(lat1))
    r = math.hypot(sin_b1, cos_b1)
    sin_b1 /= r
    cos_b1 /= r

    cos_a0 = math.hypot(cos_a1, sin_a1 * sin_b1)
    sin_a0 = sin_a1 * cos_b1
    cos_s1 = cos_a1 * cos_b1
    sin_s1 = sin_b1
    r = math.hypot(cos_s1, sin_s1)
    cos_s1 /= r
    sin_s1 /= r
    sigma1 = math.atan2(sin_s1, cos_s1)
    cos2_s1 = 1 - 2 * sin_s1**2
    sin2_s1 = 2 * sin_s1 * cos_s1
    omega1 = math.atan2(sin_a0 * sin_s1, cos_s1)

    k2 = ep2 * cos_a0**2
    t = math.sqrt(1 + k2)
    eps = (t - 1) / (t + 1)
    a1, c1 = _a1_c1(eps)
    i1_s1 = a1 * (sigma1 + _sin_series(c1, cos2_s1, sin2_s1))
    c1p = _series(_C1P_COLS, eps, eps * eps)

    tau2 = (i1_s1 * b + s12) / (b * a1)
    sigma2 = tau2 + _sin_series(c1p, math.cos(2 * tau2), math.sin(2 * tau2))
    sin_s2 = math.sin(sigma2)
    cos_s2 = math.cos(sigma2)
    cos2_s2 = 1 - 2 * sin_s2**2
    sin2_s2 = 2 * sin_s2 * cos_s2
    az2 = math.atan2(sin_a0, cos_a0 * cos_s2)
    beta2 = math.atan2(cos_a0 * sin_s2, math.sqrt((cos_a0 * cos_s2) ** 2 + sin_a0**2))
    omega2 = math.atan2(sin_a0 * sin_s2, cos_s2)

    a3, c3 = _a3_c3(a3_coeffs, c3_coeffs, eps)
    i3_s1 = a3 * (sigma1 + _sin_series(c3, cos2_s1, sin2_s1))
    i3_s2 = a3 * (sigma2 + _sin_series(c3, cos2_s2, sin2_s2))
    lambda12 = (omega2 - f * sin_a0 * i3_s2) - (omega1 - f * sin_a0 * i3_s1)
    lat2 = math.atan(math.tan(beta2) / (1 - f))
    return lat2, _wrap_pi(lon1 + lambda12), az2


def inverse(
    lat1: float, lon1: float, lat2: float, lon2: float, a: float, f: float
) -> Tuple[float, float, float]:
    """Karney's inverse geodesic solution, transcribed from MATLAB's
    ``indirectGeodeticProb``. Returns ``(s12, az1, az2)``."""
    max_iters = 17
    tol_pol = 2**14 * float(np.spacing(math.pi / 2))
    tol_eq = _EPS
    lambda12_eps = 8 * _EPS

    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    b = a * (1 - f)
    n = f / (2 - f)
    phi1, phi2, lam1, lam2 = lat1, lat2, lon1, lon2

    if abs(phi1) < tol_eq and abs(phi2) < tol_eq:
        phi1 = tol_eq if phi1 >= 0 else -tol_eq
        phi2 = tol_eq if phi2 >= 0 else -tol_eq
    swapped_points = abs(phi1) < abs(phi2)
    if swapped_points:
        phi1, phi2 = phi2, phi1
        lam1, lam2 = lam2, lam1
    swapped_lat_signs = phi1 > 0
    if swapped_lat_signs:
        phi1 = -phi1
        phi2 = -phi2

    lambda12 = _wrap_pi(lam2 - lam1)
    if abs(lambda12) < lambda12_eps:
        lambda12 = 0.0
    flipped_lambda_sign = lambda12 < 0
    if flipped_lambda_sign:
        lambda12 = -lambda12

    beta1 = math.atan((1 - f) * math.tan(phi1))
    beta2 = math.atan((1 - f) * math.tan(phi2))
    sin_b1 = math.sin(beta1)
    cos_b1 = max(_TINY, math.cos(beta1))
    sin_b2 = math.sin(beta2)
    cos_b2 = max(_TINY, math.cos(beta2))

    if lambda12 == math.pi or lambda12 == 0 or phi1 + math.pi / 2 <= tol_pol:
        sin_a1 = math.sin(lambda12)
        cos_a1 = math.cos(lambda12)
        d_lambda12 = 0.0
    else:
        sin_a1, cos_a1 = _initial_estimate(lambda12, cos_b1, cos_b2, sin_b1, sin_b2, e2)
        d_lambda12 = math.inf

    # cos(beta2)^2 - cos(beta1)^2 in the form Karney uses to avoid
    # cancellation. MATLAB subtracts the squares directly, which loses the
    # difference near the equator: lat2 = -lat1 pairs within 1e-3 degrees of
    # the equator and nearly antipodal then come out up to 2e7 m short.
    if cos_b1 < -sin_b1:
        d_cos2 = (cos_b2 - cos_b1) * (cos_b1 + cos_b2)
    else:
        d_cos2 = (sin_b1 - sin_b2) * (sin_b1 + sin_b2)
    sin_a1_lb, cos_a1_lb = _TINY, 1.0
    sin_a1_ub, cos_a1_ub = _TINY, -1.0
    a3_coeffs, c3_coeffs = _a3_c3_coeffs(n)
    for cur_iter in range(1, max_iters + 1):
        num = sin_a1 * cos_b1
        den = math.sqrt(cos_a1**2 + (sin_a1 * sin_b1) ** 2)
        mag = math.hypot(num, den)
        sin_a0 = num / mag
        cos_a0 = den / mag
        sigma1 = math.atan2(sin_b1, cos_a1 * cos_b1)
        sin_s1 = math.sin(sigma1)
        cos_s1 = math.cos(sigma1)
        sin2_s1 = math.sin(2 * sigma1)
        cos2_s1 = math.cos(2 * sigma1)
        cos_a2 = math.sqrt(max(0.0, cos_a1**2 * cos_b1**2 + d_cos2)) / cos_b2
        sigma2 = math.atan2(sin_b2, cos_a2 * cos_b2)
        sin_s2 = math.sin(sigma2)
        cos_s2 = math.cos(sigma2)
        sin2_s2 = math.sin(2 * sigma2)
        cos2_s2 = math.cos(2 * sigma2)
        k2 = ep2 * cos_a0**2
        t = math.sqrt(1 + k2)
        eps = (t - 1) / (t + 1)
        a1, c1 = _a1_c1(eps)
        i1_s1 = a1 * (sigma1 + _sin_series(c1, cos2_s1, sin2_s1))
        i1_s2 = a1 * (sigma2 + _sin_series(c1, cos2_s2, sin2_s2))
        if abs(d_lambda12) <= lambda12_eps or cur_iter == max_iters:
            az1 = math.atan2(sin_a1, cos_a1)
            az2 = math.atan2(sin_a0 / cos_b2, cos_a2)
            s12 = b * i1_s2 - b * i1_s1
            break

        a2, c2 = _a2_c2(eps)
        i2_s1 = a2 * (sigma1 + _sin_series(c2, cos2_s1, sin2_s1))
        i2_s2 = a2 * (sigma2 + _sin_series(c2, cos2_s2, sin2_s2))
        omega1 = math.atan2(sin_a0 * sin_s1, cos_s1)
        omega2 = math.atan2(sin_a0 * sin_s2, cos_s2)
        j_s1 = i1_s1 - i2_s1
        j_s2 = i1_s2 - i2_s2
        a3, c3 = _a3_c3(a3_coeffs, c3_coeffs, eps)
        i3_s1 = a3 * (sigma1 + _sin_series(c3, cos2_s1, sin2_s1))
        i3_s2 = a3 * (sigma2 + _sin_series(c3, cos2_s2, sin2_s2))
        lambda12_cur = (omega2 - f * sin_a0 * i3_s2) - (omega1 - f * sin_a0 * i3_s1)
        d_lambda12 = lambda12 - lambda12_cur
        m12 = b * (
            math.sqrt(1 + k2 * sin_s2**2) * (cos_s1 * sin_s2)
            - math.sqrt(1 + k2 * sin_s1**2) * (sin_s1 * cos_s2)
            - cos_s1 * cos_s2 * (j_s2 - j_s1)
        )
        dl_da1 = (m12 / a) * _div(1, cos_a2 * cos_b2)
        if not math.isfinite(dl_da1):
            dl_da1 = -2 * (math.sqrt(max(0.0, 1 - e2 * cos_b1**2)) / sin_b1)
        d_a1 = _div(d_lambda12, dl_da1)
        # d_a1 is inf or nan when the derivative vanishes; MATLAB's sin and
        # cos then give nan, which sends the update to bisection.
        with np.errstate(invalid="ignore"):
            sin_d = float(np.sin(d_a1))
            cos_d = float(np.cos(d_a1))
        sin_a1_new = sin_a1 * cos_d + cos_a1 * sin_d
        cos_a1_new = cos_a1 * cos_d - sin_a1 * sin_d
        # MATLAB brackets with the Newton update before evaluating it, and on
        # the wrong side, so bisection stalls: (0.1, 0) to (-0.1, 179.4)
        # degrees comes out 2e7 m short. Karney brackets with the evaluated
        # alpha1.
        cot_a1 = _div(cos_a1, sin_a1)
        if d_lambda12 > 0:
            if cot_a1 < _div(cos_a1_lb, sin_a1_lb):
                cos_a1_lb, sin_a1_lb = cos_a1, sin_a1
        elif d_lambda12 < 0:
            if cot_a1 > _div(cos_a1_ub, sin_a1_ub):
                cos_a1_ub, sin_a1_ub = cos_a1, sin_a1

        if dl_da1 > 0 and sin_a1_new > 0 and abs(d_a1) < math.pi:
            sin_a1, cos_a1 = sin_a1_new, cos_a1_new
        else:
            sin_a1 = (sin_a1_lb + sin_a1_ub) / 2
            cos_a1 = (cos_a1_lb + cos_a1_ub) / 2
        r = math.hypot(cos_a1, sin_a1)
        sin_a1 /= r
        cos_a1 /= r

    if swapped_lat_signs:
        az1 = -_wrap_pi(az1 + math.pi)
        az2 = -_wrap_pi(az2 + math.pi)
    if flipped_lambda_sign:
        az1 = -az1
        az2 = -az2
    if swapped_points:
        az1, az2 = _wrap_pi(az2 + math.pi), _wrap_pi(az1 + math.pi)
    return s12, az1, az2


def _initial_estimate(
    lambda12: float,
    cos_b1: float,
    cos_b2: float,
    sin_b1: float,
    sin_b2: float,
    e2: float,
) -> Tuple[float, float]:
    """Spherical estimate of alpha1 with Karney's mean-latitude scaling.

    MATLAB's getInitialEstimate also has a nearly antipodal branch, which
    solves Karney's astroid equation. Its test requires x close to +1, but
    x = sin(lambda12 - pi) / (f pi A3 cos(beta1)) is never positive for
    f >= 0, so the branch cannot run on an oblate ellipsoid or a sphere. On
    a prolate one it can, and its estimates leave MATLAB up to 2e7 m off;
    this estimate converges there.
    """
    w_bar = math.sqrt(max(0.0, 1 - e2 * ((cos_b1 + cos_b2) / 2) ** 2))
    omega12 = lambda12 if w_bar == 0 else lambda12 / w_bar
    if abs(omega12) > math.pi:
        omega12 = math.copysign(math.pi, omega12)
    z_re = cos_b1 * sin_b2 - sin_b1 * cos_b2 * math.cos(omega12)
    z_im = cos_b2 * math.sin(omega12)
    r = math.hypot(z_im, z_re)
    return z_im / r, z_re / r
