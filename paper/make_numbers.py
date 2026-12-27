"""Turn results/*.json into LaTeX macros and tables (paper/generated/).  Every number in the paper
comes from here, so re-running the experiments and this script regenerates the paper."""
import json, os
import numpy as np
from scipy.stats import binom

R = "results"
G = "paper/generated"
os.makedirs(G, exist_ok=True)
J = lambda n: json.load(open(f"{R}/{n}.json"))

e01, e02, e03n, e03u, e03b = J("e01_chaos"), J("e02_baseline"), J("e03_nist"), J("e03_testu01"), J("e03_bytes")
e04, e05, e06, e07, e08, e09, e10 = (J(n) for n in ("e04_image_metrics", "e05_learning_attack", "e06_portability",
                                                     "e07_speed", "e08_robustness", "e09_video_medical", "e10_cpa"))
bt, tf, tl = J("baseline_training"), J("training_full"), J("training_light")
assert not e07.get("fake") or os.environ.get("DRAFT"), "results/e07_speed.json is a placeholder: run experiments/e07_speed.py"

M = {}
f = lambda x, d=2: f"{x:,.{d}f}"
pct = lambda x, d=2: f"{100 * x:.{d}f}"

# ---------------------------------------------------------------- baseline
M["BaseParams"] = f"{bt['params']:,}"
M["BaseRMSE"] = f(bt["val_rmse"], 4)
M["CPAQueries"] = str(e02["cpa"]["queries"])
M["CPAPixels"] = pct(e02["cpa"]["pixels_recovered"], 3)
M["CPASeconds"] = f(e02["cpa"]["seconds"], 2)
M["CPABigQueries"] = str(e02["cpa_512"]["queries"])
M["CPABigBytes"] = pct(e02["cpa_512"]["bytes_recovered"], 4)
d = e02["fixed_key_differential"]
M["BaseFixNPCR"], M["BaseFixNPCRmin"], M["BaseFixNPCRmax"], M["BaseFixUACI"] = (f(d[k], 1) for k in ("npcr_mean", "npcr_min", "npcr_max", "uaci_mean"))
M["BaseFixTrials"] = str(d["changes"])
M["BaseFreshNPCR"] = f(e02["fresh_key_npcr"]["npcr"], 2)
lo = e02["lossless"]
M["BaseLossImgs"], M["BaseLossTrials"] = str(lo["images_with_errors"]), str(lo["trials"])
M["BaseLossMean"], M["BaseLossMax"] = f(lo["mean_wrong_bits"], 1), str(max(lo["wrong_bits"]))
M["BasePortOne"] = pct(e02["portability"]["one sample at a time"]["z_bytes_changed"], 1)
M["BaseZchiP"] = f"{e03b['baseline_z']['chi2_p']:.0e}".replace("e-", r"\times10^{-") + "}"
M["BaseKsTwoFiveSix"] = f(e02["speed"]["256x256"]["keystream"], 1)
M["BaseKsFiveTwelve"] = f(e02["speed"]["512x512"]["keystream"], 1)
M["BaseEncTwoFiveSix"] = f(e02["speed"]["256x256"]["encrypt"], 3)

# ---------------------------------------------------------------- design
M["ChaosBits"] = "62"
M["AccFull"], M["AccLight"] = f"{tf['max_accumulator']:,}", f"{tl['max_accumulator']:,}"
M["ParamsFull"], M["ParamsLight"] = f"{tf['parameters']:,}", f"{tl['parameters']:,}"
M["RMSEFull"], M["RMSELight"], M["RMSEPersist"] = f(tf["val_rmse"], 4), f(tl["val_rmse"], 4), f(tf["persistence_rmse"], 3)
M["LyapLorenz"] = f(e01["Lorenz (integer), x"]["lyapunov"][0], 3)
M["LyapChen"] = f(e01["Chen (integer), x'"]["lyapunov"][0], 3)

# ---------------------------------------------------------------- portability
impl = sum(len(e06["light"][k]) for k in ("python", "c"))
M["PortImpls"] = str(impl)

# ---------------------------------------------------------------- randomness
def tpl(name):
    return e03n[name]["Non-overlapping template"]["members_below"]
M["NistTplLight"], M["NistTplFull"] = str(tpl("light")), str(tpl("full"))
M["NistTplExpected"] = f(148 * binom.cdf(int(np.ceil(e03n['light']['Frequency']['threshold'])) - 1, 100, 0.99), 1)
M["NistTplProb"] = f(binom.cdf(int(np.ceil(e03n['light']['Frequency']['threshold'])) - 1, 100, 0.99), 3)

# ---------------------------------------------------------------- images
sets = [k for k in e04 if not k.startswith("baseline")]
allimg = [v for k in sets for v in e04[k].values()]
M["MetImages"] = str(len({(k.split('/')[1], n) for k in sets for n in e04[k]}))
M["MetEntropy"] = f(np.mean([np.mean(v["entropy"]) for v in allimg]), 4)
M["MetNPCRfixed"] = f(np.mean([np.mean(v["npcr_fixed"]) for v in allimg]), 2)
M["MetNPCRfixedMin"] = f(np.min([np.min(v["npcr_fixed"]) for v in allimg]), 2)
chis = [p for v in allimg for p in v["chi2_p"]]
M["ChiFail"], M["ChiChannels"], M["ChiExpected"] = str(sum(p < 0.01 for p in chis)), str(len(chis)), f(0.01 * len(chis), 1)

# ---------------------------------------------------------------- attacks
M["CPAProposed"] = pct(e10["proposed-fixed"]["recovered_bytes"], 2)
M["CPAProposedSIV"] = pct(e10["proposed"]["recovered_bytes"], 2)
M["KpaTrain"] = f"{e05['setup']['train']:,}"
M["KpaTest"] = f"{e05['setup']['test']:,}"

# ---------------------------------------------------------------- speed
im = e07["images"]
M["SpeedLightFiveTwelve"] = f(im["512x512"]["light"]["encrypt"], 2)
M["SpeedFullFiveTwelve"] = f(im["512x512"]["full"]["encrypt"], 2)
M["SpeedRatio"] = f"{im['512x512']['full']['encrypt'] / im['512x512']['light']['encrypt']:.0f}"
M["CipherOnlyFiveTwelve"] = f(im["512x512"]["cipher stages only"]["encrypt"], 3)
M["AESFiveTwelve"] = f(1000 * im["512x512"]["AES-256-GCM"]["encrypt"], 2)
cr = e07["c_reference"]
M["CLightRate"] = f(cr["light"]["bytes_per_second"] / 1e6, 1)
M["CFullRate"] = f(cr["full"]["bytes_per_second"] / 1e6, 2)
M["RamFull"] = f"{cr['full']['ram_per_lane_bytes']:,}"
M["MFourDataFull"] = f"{cr['full'].get('cortex_m4_rodata', 0):,}"
M["RamLight"] = f"{cr['light']['ram_per_lane_bytes']:,}"
M["MFourText"] = f"{cr['light'].get('cortex_m4_text', 0):,}"
M["MFourData"] = f"{cr['light'].get('cortex_m4_rodata', 0):,}"
M["HaveMFour"] = "1" if "cortex_m4_text" in cr["light"] else "0"

# ---------------------------------------------------------------- video
v = e09["video"]["6.2.* / light"]
M["VideoFps"] = f(v["encrypt_fps"], 1)
M["VideoPlainCorr"] = f(v["plain_interframe_corr"], 3)

with open(f"{G}/numbers.tex", "w") as o:
    for k, val in M.items():
        o.write(f"\\newcommand{{\\{k}}}{{{val}}}\n")


# ================================================================ tables
def tabular(cols, header, rows, size=r"\footnotesize", sep="4pt"):
    s = [size, rf"\setlength{{\tabcolsep}}{{{sep}}}", rf"\begin{{tabular}}{{{cols}}}", r"\toprule", header + r" \\", r"\midrule"]
    for r in rows:
        s.append(r if r.startswith("\\") else r + r" \\")
    s += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(s) + "\n"


def write(name, text):
    open(f"{G}/{name}.tex", "w").write(text)


# summary ---------------------------------------------------------
c512 = im["512x512"]
s = [
    ("Key", r"7 reals, $10^{-14}$ precision (claimed $2^{326}$)", "fresh key needed for every image", r"256-bit master key; per-image session key (SIV)"),
    ("Keystream depends on image", "no", "no", "yes (HMAC-SHA-256 tag)"),
    ("Chosen-plaintext attack", "resisted (all-white/black test)",
     rf"{M['CPAPixels']}\,\% of pixels from {M['CPAQueries']} images", rf"{M['CPAProposed']}\,\% (chance) even with fixed keystream"),
    ("NPCR, one bit changed, same key", r"99.6048\,\%", rf"{M['BaseFixNPCR']}\,\% (min {M['BaseFixNPCRmin']}\,\%)",
     rf"{M['MetNPCRfixed']}\,\% (min {M['MetNPCRfixedMin']}\,\%)"),
    ("Exact decryption", "yes", rf"{M['BaseLossImgs']} of {M['BaseLossTrials']} images lose bits", "always (tested)"),
    ("Same keystream on other devices", "not discussed", rf"no: {M['BasePortOne']}\,\% of key bytes change with batch size 1",
     rf"yes: {M['PortImpls']} implementations, 6 ISAs"),
    ("Integrity / tamper detection", "no", "no", "every modification detected"),
    ("NIST SP 800-22", "15 tests, 1 sequence per signal", r"$Z$ bytes fail $\chi^2$", r"15 tests, 100 sequences, pass"),
    ("Learning attack (bit accuracy)", "not tested", f(e05["baseline"]["bit_accuracy"], 3),
     f(e05.get("proposed", e05.get("proposed-fixed", {"bit_accuracy": float("nan")}))["bit_accuracy"], 3) + rf" (majority guess {f(e05['prior']['bit_accuracy'], 3)})"),
    (r"Time, $512\times512$ colour", r"1.44\,s (AES: 75\,s)", rf"{M['BaseKsFiveTwelve']}\,s keystream (our Python)",
     rf"{M['SpeedLightFiveTwelve']}\,s light, {M['SpeedFullFiveTwelve']}\,s full"),
    ("Video, 16-bit medical images", "no", "no", "yes"),
]
write("tab_summary", tabular("p{3.6cm}p{3.6cm}p{4.4cm}p{4.9cm}", r"Property & Claim in \cite{zhou2025} & Original, measured & NCI (proposed)",
                             [" & ".join(r) for r in s]))

# chaos -----------------------------------------------------------
rows = []
names = {"Lorenz (integer), x": "Lorenz (integer)", "Chen (integer), x'": "Chen (integer)",
         "Integer LSTNet (full)": "Closed loop, full", "Integer LSTNet (light)": "Closed loop, light",
         "Control: quasi-periodic": "Quasi-periodic control"}
for k, lab in names.items():
    r = e01[k]
    ly = rf"{r['lyapunov'][0]:.3f}" if "lyapunov" in r else "--"
    rows.append(f"{lab} & {ly} & {r['zero_one'][0]:.3f} & {r['permutation_entropy'][0]:.3f} & {r['sample_entropy'][0]:.3f} & {r['correlation_dimension'][0]:.2f}")
write("tab_chaos", tabular("lrrrrr", r"Signal & LE & 0--1 & PE & SampEn & CD", rows, sep="3pt"))

# NIST ------------------------------------------------------------
gens = [("light", "light"), ("full", "full"), ("baseline_z", r"orig.\ $Z$"), ("network_only", "net only")]
rows = []
for t in e03n["light"]:
    cells = []
    for g, _ in gens:
        r = e03n[g][t]
        mark = "" if r["members_below"] == 0 and r["members_nonuniform"] == 0 else "*"
        if r["members"] > 1:
            cells.append(f"{r['min_passed']}/{r['sequences']}" + (f" ({r['members_below']})" if r["members_below"] else ""))
        else:
            cells.append(f"{r['min_passed']}/{r['sequences']}")
    rows.append(f"{t} & " + " & ".join(cells))
write("tab_nist", tabular("lrrrr", "Test & " + " & ".join(n for _, n in gens), rows, size=r"\scriptsize", sep="3pt"))

# TestU01 ---------------------------------------------------------
rows = []
for g, lab in gens:
    u, b = e03u[g], e03b[g]
    cell = lambda bat: f"{len(u[bat]['failures'])}/{len(u[bat]['suspicious'])}"
    rows.append(f"{lab} & {cell('RabbitFile')} & {cell('AlphabitFile')} & {b['chi2_p']:.2g} & {b['serial_corr']:.1e}")
write("tab_testu01", tabular("lrrrr", r"Stream & Rabbit & Alphabit & byte $\chi^2$ $p$ & lag-1 corr.", rows, sep="3pt")
      + r"\\[2pt]\parbox{\columnwidth}{\scriptsize Rabbit has 40 and Alphabit 17 statistics; entries are failures ($p<10^{-10}$) / suspicious ($p<10^{-3}$). Original $Z$ and the raw network outputs are shorter streams (" + f"{e03u['baseline_z']['bits'] / 2**20:.0f} and {e03u['network_only']['bits'] / 2**20:.0f}" + r" Mbit).}" + "\n")

# portability -----------------------------------------------------
rows = []
for grp, pre in (("python", ""), ("c", "C, ")):
    for k in e06["light"][grp]:
        ok = [e06[m][grp][k] == e06[m]["reference"] for m in ("light", "full")]
        rows.append(f"{pre}{k} & " + " & ".join("yes" if o else "NO" for o in ok))
rows += [r"\midrule", r"Original scheme & $Z$ bytes changed & pixels correct", r"\midrule"]
port = e02["portability"]
for k, lab in (("batch of 4096", "batch 4096"), ("batch of 333", "batch 333"),
               ("one sample at a time", "batch 1"), ("float64", "float64")):
    rows.append(f"{lab} & {pct(port[k]['z_bytes_changed'], 2)}\\,\\% & {pct(port[k]['pixels_correct'], 2)}\\,\\%")
write("tab_port", tabular("lrr", r"NCI implementation & light & full", rows, sep="3pt")
      + r"\\[2pt]\parbox{\columnwidth}{\scriptsize NCI: ``yes'' means the SHA-256 of the keystream for one key equals the reference. Original: the same trained network and key evaluated in different ways; the reference uses batch 65,536 and decryption uses the reference keystream.}" + "\n")

# metrics ---------------------------------------------------------
def agg(rs, fixed_only=False):
    ent = [x for r in rs for x in r["entropy"]]
    chi = [x for r in rs for x in r["chi2_p"]]
    cor = [abs(x) for r in rs for c in r["corr"] for x in c]
    nf = [x for r in rs for x in r["npcr_fixed"]]
    uf = [x for r in rs for x in r["uaci_fixed"]]
    row = [f"{np.mean(ent):.4f} ({np.min(ent):.4f})", f"{sum(p >= 0.01 for p in chi)}/{len(chi)}", f"{np.max(cor):.4f}"]
    if fixed_only:
        row += ["--", "--"]
    else:
        n = [x for r in rs for x in r["npcr"]]; u = [x for r in rs for x in r["uaci"]]
        row += [f"{np.mean(n):.3f} ({np.min(n):.2f})", f"{np.mean(u):.3f}"]
    row += [f"{np.mean(nf):.3f} ({np.min(nf):.2f})", f"{np.mean(uf):.3f}"]
    if not fixed_only:
        row.append(f"{sum(r['wrong_key_rejected'] for r in rs)}/{len(rs)}")
    else:
        row.append("--")
    return row


rows = []
lab = {"sipi": "USC-SIPI", "kodak": "Kodak", "bsds": "BSDS500 test"}
for k in sorted(sets, key=lambda s: (["sipi", "kodak", "bsds"].index(s.split("/")[1]), s.split("/")[0])):
    model, dset = k.split("/")
    rows.append(f"{lab[dset]} ({len(e04[k])}) & NCI {model} & " + " & ".join(agg(list(e04[k].values()))))
if "baseline/sipi" in e04:
    rows.append(r"\midrule")
    rows.append(f"USC-SIPI ({len(e04['baseline/sipi'])}) & original & " + " & ".join(agg(list(e04["baseline/sipi"].values()), True)))
write("tab_metrics", tabular("llrrrrrrrr",
                             r"Images & Scheme & Entropy & $\chi^2$ pass & max $|r|$ & NPCR (\%) & UACI (\%) & NPCR fixed (\%) & UACI fixed & wrong key rejected",
                             rows, sep="3pt")
      + r"\\[2pt]\parbox{\textwidth}{\scriptsize Per colour channel. $\chi^2$ pass: channels whose histogram passes at $p\ge0.01$ (about 1\,\% of channels are expected to fail). $|r|$: adjacent-pixel correlation (horizontal, vertical, diagonal pooled per channel). NPCR/UACI: one random bit of one pixel changed; ``fixed'': the same keystream for both images (SIV bypassed for NCI, same key for the original). Ideal: entropy 8, NPCR 99.6094\,\%, UACI 33.4635\,\%. Wrong key: master key with one bit flipped. NCI without the SHAKE-256 layer. The original scheme processes channels separately, so a change in one channel leaves the other two unchanged.}" + "\n")

# KPA -------------------------------------------------------------
rows = []
for k, lab in (("prior", "No ciphertext (majority guess)"), ("baseline", "Original (fixed key)"),
               ("proposed-fixed", "NCI, fixed keystream"), ("proposed", "NCI (SIV, fixed nonce)")):
    if k in e05:
        r = e05[k]
        rows.append(f"{lab} & {r['bit_accuracy']:.4f} & {100 * r['byte_accuracy']:.2f} & {r['psnr_soft']:.2f}")
write("tab_kpa", tabular("lrrr", r"Target & bit acc. & byte acc.\ (\%) & PSNR (dB)", rows, sep="3pt"))

# robustness ------------------------------------------------------
rows = []
for k, r in e08.items():
    rows.append(f"{k} & {'yes' if r['whole_detected'] else 'no'} & {r['whole_psnr']:.1f} & {100 * r['tiles_authentic']:.1f}\\,\\% & no & {r['baseline_psnr']:.1f}")
write("tab_robust", tabular("lrrrrr", r"Damage & \multicolumn{2}{c}{NCI whole} & tiles & \multicolumn{2}{c}{Original} \\ & detected & PSNR & authentic & detected & PSNR", rows, sep="3pt")
      )

# speed -----------------------------------------------------------
def sec(t):
    if t >= 0.01:
        return f"{t:.3g}"
    m, e = f"{t:.1e}".split("e")
    return rf"${m}\cdot10^{{{int(e)}}}$"


cols = ["light", "full", "light+shake", "cipher stages only", "AES-256-GCM", "ChaCha20-Poly1305"]
labs = ["NCI light", "NCI full", "light + SHAKE", "cipher stages", "AES-256-GCM", "ChaCha20-P."]
rows = []
for c, l in zip(cols, labs):
    rows.append(f"{l} & " + " & ".join(sec(im[s][c]['encrypt']) for s in im))
rows.append(r"\midrule")
rows.append(r"Original (keystream) & " + f"{e02['speed']['256x256']['keystream']:.3g} & {e02['speed']['512x512']['keystream']:.3g} & -- & --")
write("tab_speed", tabular("l" + "r" * len(im), "Encrypt & " + " & ".join(s.replace("x", r"$\times$") for s in im), rows, sep="3pt")
      + r"\\[2pt]\parbox{\columnwidth}{\scriptsize Best of several runs, whole pipeline including key derivation and tag. Decryption times are similar (results/e07\_speed.json).}" + "\n")

# video & medical -------------------------------------------------
rows = []
for k, r in e09["video"].items():
    rows.append(f"{k.replace('*', r'$\ast$')} ({r['frames']} fr., {r['size'][0]}$^2$) & {r['encrypt_fps']:.1f} fps & {r['plain_interframe_corr']:.3f} $\\to$ {r['cipher_interframe_corr']:.4f} & {r['repeated_frame_npcr']:.2f}")
rows.append(r"\midrule")
rows.append(r"Medical (int16) & lossless & byte entropy & corr.\ $r$ ")
for k, r in e09["medical"].items():
    rows.append(f"{r['modality']} {r['shape'][0]}$\\times${r['shape'][1]} & {'yes' if r['lossless'] else 'no'} & {r['plain_byte_entropy']:.2f} $\\to$ {r['cipher_byte_entropy']:.3f} & {r['plain_corr_h']:.3f} $\\to$ {r['cipher_corr_h']:.3f}")
write("tab_video", tabular("lrrr", r"Video & encrypt & inter-frame $r$ & NPCR rep.", rows, sep="3pt"))

print(json.dumps(M, indent=0)[:3000])
