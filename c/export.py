"""Write nci_weights.h for the C reference:  python -m c.export light c/nci_weights.h"""
import sys
from nci.lstnet import Weights


def header(name):
    w = Weights.load(name)
    out = [f"/* {name} model, {w.count} parameters, SHA-256 {w.digest.hex()} */", "#include <stdint.h>",
           f"#define NCI_C {w.filters}", f"#define NCI_H {w.hidden}", f"#define NCI_SKIP {int(w.skip)}"]
    for k in sorted(w.p):
        v = w.p[k]
        t = "int8_t" if v.ndim == 2 else "int32_t"
        out.append(f"static const {t} {k.replace('.', '_')}[{v.size}] = {{{','.join(map(str, v.ravel().tolist()))}}};")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    open(sys.argv[2], "w").write(header(sys.argv[1]))
