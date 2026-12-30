"""Supply only SNAPy's scalar AcousticFilter to the CUDA lab (no Torch dependency)."""

import hashlib
from pathlib import Path

sha = "c3cc3c572de9e52da11a1cc7d8dc31b77fa8a9d4"
header = Path(__file__).resolve().parents[4] / "src/hydro/acoustic_filter.h"
data = header.read_bytes()
if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != sha:
    raise ValueError(
        "The reference header has changed. Review the directional overload before regenerating."
    )
src = data.decode()
# Keep the original kernel untouched and add one overload that reads
# a directional scalar field instead of the packet's first row.
pair = src[
    src.index("  DISPATCH_MACRO void pair(") : src.index(
        "  DISPATCH_MACRO void exchange("
    )
]
assert pair.count("field(IDN, j) - field(IDN, i)") == 1
other = pair.replace("void pair(", "void directed(const Real *g, ").replace(
    "field(IDN, j) - field(IDN, i)", "g[j] - g[i]"
)
src = src.replace(pair, pair + other)
src = src.replace(
    "#include <snap/snap.h>",
    """
#define DISPATCH_MACRO __device__ __forceinline__
namespace snap {enum {IDN=0, IVX=1, IVY=2, IVZ=3, IPR=4, ICY=5};}
""",
)
Path(__file__).with_name("operator.cuh").write_text(src)
