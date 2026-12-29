"""Compare every preset and its parameter block with a table of upstream's fields.

Sources: src/shading/grade/cinema.blood and cinema_stocks.blood.
"""
import struct
import sys


def lin(v):
    v /= 255
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


FIELDS = """veiling_fraction core_weight wing_power exposure_ev sensor_curve bloom_threshold bloom_radius_px
bloom_intensity halation_intensity halation_threshold star_intensity pyramid_bloom anamorphic_stretch ca_px vignette
grain grain_seed ambient_r ambient_g ambient_b ambient_a ambient_strength ambient_u ambient_v ambient_radius print_tooth
print_65mm log_contrast veiling_glare coating diffusion agx_ocio grain_size_px grain_chroma mtf_softness_px
corner_softness_px distortion_k1 toe_lift toe_warmth subtractive_sat print_warmth halation_spread gate_weave_px
exposure_flicker layered_halation spectral_ca diffraction diffraction_blades diffraction_angle_deg
diffraction_threshold""".split()
WHOLE = {"pyramid_bloom", "grain_seed", "agx_ocio", "layered_halation", "spectral_ca", "diffraction_blades"}

NONE = dict.fromkeys(FIELDS, 0)
NONE.update(core_weight=0.4, wing_power=1.2, bloom_threshold=0.55, bloom_radius_px=24, star_intensity=-1,
            ambient_r=lin(22), ambient_g=lin(26), ambient_b=lin(34), ambient_a=1, ambient_u=0.5, ambient_v=0.5,
            ambient_radius=0.7, log_contrast=1, diffraction_threshold=4)


def look(base=NONE, rgb=None, **changes):
    g = dict(base, **changes)
    if rgb:
        g.update(ambient_r=lin(rgb[0]), ambient_g=lin(rgb[1]), ambient_b=lin(rgb[2]), ambient_strength=changes.get("ambient_strength", 1))
    return g


def stock(*v):
    names = ("bloom_threshold bloom_radius_px bloom_intensity halation_threshold halation_intensity halation_spread "
             "diffusion ca_px vignette grain grain_size_px grain_chroma mtf_softness_px corner_softness_px distortion_k1 "
             "toe_lift toe_warmth subtractive_sat print_warmth gate_weave_px exposure_flicker log_contrast").split()
    return look(agx_ocio=1, pyramid_bloom=1, star_intensity=0, **dict(zip(names, v)))


crimson = look(rgb=(38, 6, 8), bloom_threshold=0.5, bloom_radius_px=36, bloom_intensity=0.22, halation_intensity=0.42,
               ca_px=0.9, vignette=0.34, grain=0.028, ambient_radius=0.9)
LOOKS = {
    "none": NONE,
    "apple_dark": look(rgb=(20, 24, 32), bloom_threshold=0.62, bloom_radius_px=30, bloom_intensity=0.12,
                       halation_intensity=0.04, ca_px=0.4, vignette=0.22, grain=0.012, ambient_v=0.38, ambient_radius=0.85),
    "studio_neutral": look(rgb=(14, 14, 14), ambient_strength=0.12, bloom_threshold=4, bloom_radius_px=12, vignette=0.18,
                           grain=0.005, ambient_radius=1.25),
    "crimson_halation": crimson,
    "neon_dark": look(rgb=(9, 14, 27), pyramid_bloom=1, anamorphic_stretch=3.5, bloom_threshold=0.64, bloom_radius_px=52,
                      bloom_intensity=0.72, halation_intensity=0.07, ca_px=0.6, vignette=0.32, grain=0.008),
    "crimson_cinema": look(crimson, pyramid_bloom=1, anamorphic_stretch=1.5, bloom_threshold=0.58, bloom_radius_px=64,
                           bloom_intensity=0.38, halation_intensity=0.64, grain=0.016),
    "editorial_print": look(rgb=(30, 27, 23), bloom_threshold=0.7, bloom_radius_px=16, bloom_intensity=0.06,
                            halation_intensity=0.05, vignette=0.12, grain=0.045, ambient_v=0.45, ambient_radius=1.3),
    "film_35mm": look(agx_ocio=1, print_65mm=0.12, pyramid_bloom=1, bloom_threshold=2.2, bloom_intensity=0.03,
                      star_intensity=0, halation_threshold=1.35, halation_intensity=0.1, diffusion=0.08, ca_px=0.25,
                      vignette=0.14, grain=0.008, log_contrast=1.06),
    "clean_digital": look(agx_ocio=1, star_intensity=0),
    "kodak_5219_35mm": stock(2.2, 14, .018, 2.4, .032, .28, .04, .20, .12, .020, 1.8, .28, .45, .35, -.005, .018, .16, .20, .10, .20, .004, 1.07),
    "kodak_5247_1980": stock(2.0, 18, .028, 2.1, .055, .42, .08, .38, .16, .028, 2.2, .36, .72, .60, -.009, .028, .48, .24, .18, .30, .006, 1.04),
    "kodak_2383_warm": stock(2.3, 14, .020, 2.5, .036, .25, .02, .16, .15, .017, 1.6, .24, .35, .25, -.004, .015, -.36, .30, .26, .16, .003, 1.13),
    "kodak_2383_cool": stock(2.5, 14, .014, 2.8, .022, .20, .02, .14, .12, .016, 1.6, .20, .35, .22, -.004, .016, -.48, .22, -.26, .16, .003, 1.11),
    "super16_grain": stock(1.9, 18, .032, 2.0, .065, .48, .10, .48, .20, .038, 2.8, .40, .85, .75, -.012, .025, .26, .26, .08, .45, .008, 1.05),
}


def params(g, k):
    """gpu_params for looks inside every limit and without the optical camera."""
    f = lambda *names: [g[n] for n in names]
    return (f("bloom_threshold") + [g["bloom_radius_px"] / 2 * k] + f("bloom_intensity", "halation_intensity")
            + [g["ca_px"] * k] + f("vignette", "grain", "ambient_r", "ambient_g", "ambient_b", "ambient_strength",
                                   "ambient_u", "ambient_v", "ambient_radius", "print_tooth")
            + [1 + g["anamorphic_stretch"] if g["pyramid_bloom"] else 0]
            + f("print_65mm", "veiling_glare", "coating", "diffusion", "log_contrast", "agx_ocio", "halation_threshold",
                "star_intensity", "grain_size_px", "grain_chroma", "mtf_softness_px", "corner_softness_px",
                "distortion_k1", "toe_lift", "toe_warmth", "subtractive_sat", "print_warmth", "halation_spread",
                "gate_weave_px", "exposure_flicker") + [0] * 12)


real = lambda word: struct.unpack("<d", struct.pack("<Q", int(word)))[0]
if __name__ == "__main__":
    seen = 0
    for line in open(sys.argv[1] + "/out.txt"):
        kind, name, *words = line.split()
        g = LOOKS[name]
        if kind == "look":
            want = [g[f] for f in FIELDS]
            got = [int(w) if f in WHOLE else real(w) for f, w in zip(FIELDS, words)]
            assert all(w == "0" for w in words[len(FIELDS):]), name
        else:
            want, got = params(g, 1440 / 1080), [real(w) for w in words]
        assert len(got) == len(want)
        for i, (a, b) in enumerate(zip(got, want)):
            assert abs(a - b) < 1e-12, (kind, name, i, a, b)
        seen += 1
    assert seen == 2 * len(LOOKS) == 28
    print("gradelook: 14 looks match upstream's fields and parameter blocks")
