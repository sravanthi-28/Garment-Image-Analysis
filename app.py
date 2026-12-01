"""Streamlit app: Garment Image Analysis & Preprocessing.

Run with:  streamlit run app.py
"""
import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src import visualization
from src.localization import DEFAULT_MIN_DELTA, METHODS
from src.pipeline import ESTIMATE_DISCLAIMER, METHOD_NOTES, analyze_image
from src.preprocessing import DEFAULT_MAX_SIDE, standardize_pixels
from src.validation import ImageValidationError

st.set_page_config(page_title="Garment Image Analysis", page_icon="👕", layout="wide")

st.title("👕 Garment Image Analysis & Preprocessing")
st.caption(
    "Traditional OpenCV/NumPy pipeline. Garment location and the foreground/"
    "background split are **heuristic estimates**, not semantic segmentation."
)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    method = st.selectbox(
        "Localization method",
        METHODS,
        format_func=lambda m: {"color_distance": "Colour distance (fast)", "grabcut": "GrabCut (slower)"}[m],
    )
    st.caption(METHOD_NOTES[method])
    max_side = st.slider("Working size (longest side, px)", 256, 1024, DEFAULT_MAX_SIDE, step=64)
    min_delta = st.slider(
        "Minimum colour difference",
        4.0, 40.0, float(DEFAULT_MIN_DELTA), step=1.0,
        disabled=(method != "color_distance"),
        help="Lower = more sensitive (more background may be included). Higher = stricter.",
    )
    st.divider()
    st.markdown(
        "**Tips**\n- Plain, evenly lit backgrounds work best.\n"
        "- Avoid garments the same colour as the background.\n"
        "- Use only images you are allowed to use."
    )

files = st.file_uploader(
    "Upload garment image(s)", type=["jpg", "jpeg", "png"], accept_multiple_files=True
)

if not files:
    st.info("Upload one or more JPG / JPEG / PNG garment images to begin.")
    st.stop()


def render_result(res, idx: int):
    r = res.report

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dimensions", f"{r['width']} × {r['height']} px")
    c2.metric("Format", r["format"])
    c3.metric("File size", f"{r['file_size_kb']:.1f} KB")
    c4.metric("Mean brightness", f"{r['mean_brightness_0_255']:.1f} / 255")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Foreground (est.)", f"{r['foreground_pct']:.1f}%")
    c6.metric("Background (est.)", f"{r['background_pct']:.1f}%")
    c7.metric("Processing time", f"{r['processing_time_ms']:.0f} ms")
    c8.metric("Method", r["method"])

    if r["bbox_original_xywh"]:
        bx, by, bw, bh = r["bbox_original_xywh"]
        wx, wy, ww, wh = r["bbox_working_xywh"]
        st.write(
            f"**Estimated bounding box** (x, y, w, h) — original image: "
            f"`({bx}, {by}, {bw}, {bh})` · working image "
            f"({r['working_width']}×{r['working_height']}): `({wx}, {wy}, {ww}, {wh})`"
        )
    else:
        st.write("**Estimated bounding box:** none found")
    st.caption(ESTIMATE_DISCLAIMER)

    for w in r["warnings"]:
        st.warning(w)

    left, right = st.columns(2)
    left.image(
        visualization.to_rgb(res.original_bgr),
        caption=f"Original ({r['width']}×{r['height']})",
        use_container_width=True,
    )
    right.image(
        visualization.to_rgb(res.processed_bgr),
        caption="Processed: estimated garment mask (red tint) + bounding box (green)",
        use_container_width=True,
    )

    t_mask, t_color, t_norm, t_cmp, t_json = st.tabs(
        ["Mask", "Colour spaces", "Normalization", "Matplotlib comparison", "Report (JSON)"]
    )
    with t_mask:
        a, b = st.columns(2)
        a.image(res.mask_bgr, caption="Binary mask (white = estimated garment)", use_container_width=True)
        dist = res.loc.distance_map
        dist_vis = (255 * (dist / max(float(dist.max()), 1e-6))).astype("uint8")
        b.image(dist_vis, caption="Colour distance from background", use_container_width=True, clamp=True)
    with t_color:
        a, b, c = st.columns(3)
        a.image(res.prep.gray, caption="Grayscale", use_container_width=True)
        b.image(res.prep.hsv, caption="HSV (channels shown as RGB)", use_container_width=True)
        c.image(res.prep.lab, caption="LAB (blurred, used for analysis)", use_container_width=True)
    with t_norm:
        raw = res.prep.resized_bgr
        minmax = res.prep.normalized
        zscore = standardize_pixels(raw)
        st.table(
            pd.DataFrame(
                {
                    "dtype": [str(raw.dtype), str(minmax.dtype), str(zscore.dtype)],
                    "min": [float(raw.min()), float(minmax.min()), float(zscore.min())],
                    "max": [float(raw.max()), float(minmax.max()), float(zscore.max())],
                    "mean": [float(raw.mean()), float(minmax.mean()), float(zscore.mean())],
                },
                index=["Raw (uint8)", "Min-max normalized [0,1]", "Z-score standardized"],
            ).round(4)
        )
        st.caption("Min-max normalization divides by 255. Z-score subtracts the per-channel mean and divides by the std.")
    with t_cmp:
        fig = visualization.comparison_figure(res.original_bgr, res.processed_bgr, r["filename"])
        st.pyplot(fig)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        st.download_button(
            "Download comparison (PNG)", buf.getvalue(),
            file_name=f"{Path(r['filename']).stem}_comparison.png", mime="image/png", key=f"png_{idx}",
        )
    with t_json:
        text = json.dumps(r, indent=2)
        st.code(text, language="json")
        st.download_button(
            "Download report (JSON)", text,
            file_name=f"{Path(r['filename']).stem}_report.json", mime="application/json", key=f"json_{idx}",
        )


rows = []
for i, f in enumerate(files):
    st.divider()
    st.subheader(f.name)
    try:
        result = analyze_image(f.getvalue(), f.name, max_side=max_side, method=method, min_delta=min_delta)
    except ImageValidationError as exc:
        st.error(f"❌ {exc}")
        continue
    except Exception as exc:  # last-resort guard so one bad file never crashes the app
        st.error(f"Unexpected error while processing this image: {exc}")
        continue
    render_result(result, i)
    r = result.report
    rows.append(
        {
            "file": r["filename"],
            "size_px": f"{r['width']}x{r['height']}",
            "format": r["format"],
            "kb": r["file_size_kb"],
            "brightness": r["mean_brightness_0_255"],
            "bbox_original": str(tuple(r["bbox_original_xywh"])) if r["bbox_original_xywh"] else "none",
            "foreground_%": r["foreground_pct"],
            "background_%": r["background_pct"],
            "time_ms": r["processing_time_ms"],
            "warnings": len(r["warnings"]),
        }
    )

if len(rows) > 1:
    st.divider()
    st.subheader("Batch summary")
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True)
    st.download_button("Download summary (CSV)", df.to_csv(index=False), file_name="summary.csv", mime="text/csv")
