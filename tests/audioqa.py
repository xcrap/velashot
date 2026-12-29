"""Compare the report of an empty track with the schema in upstream's qa_tests.blood."""
import json, sys

got = json.load(open(sys.argv[1] + "/out.txt"))
want = {
    "passed": False, "sample_rate": 48000, "frames": 0, "duration_ms": 0,
    "integrated_lufs": -120.0, "max_momentary_lufs": -120.0, "true_peak_dbtp": -120.0, "lra_lu": 0.0,
    "rms_dbfs": -120.0, "peak_dbfs": -120.0, "crest_factor_db": 0.0,
    "spectral_bands_db": {"sub_20_80hz": -120.0, "low_80_250hz": -120.0, "mid_250_4000hz": -120.0,
                          "high_4000_20000hz": -120.0, "sub_side_below_120hz": -120.0},
    "stereo_correlation": 0.0, "dc_offset": 0.0, "click_count": 0, "max_step": 0.0,
    "seam_delta": 0.0, "seam_ok": False, "clipped_samples": 0,
}
if got != want or list(got) != list(want):
    sys.exit("the report differs: %r" % got)
