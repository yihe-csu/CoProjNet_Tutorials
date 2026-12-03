"""Core stdlib-safe utilities, input verification, and fixed-frame figure export."""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import hashlib
import io
import json
import os
import sys


def resolve_project(project_root=None, *, require_common=False):
    """Locate one source checkout while allowing independent user-data folders."""
    root=Path(project_root or os.environ.get('COPROJNET_TUTORIAL_ROOT',Path.cwd())).resolve()
    root=next((p for p in [root,*root.parents] if (p/'coprojnet_tutorials').is_dir()),root)
    bundled=root/'vendor/CoProjNet'
    code=Path(os.environ.get('COPROJNET_CODE_ROOT',bundled if bundled.is_dir() else root.parent/'CoProjNet-main-github')).resolve()
    if not (code/'src/model.py').is_file():
        raise FileNotFoundError('Set COPROJNET_CODE_ROOT to a compatible CoProjNet source checkout.')
    for name,module in list(sys.modules.items()):
        if name!='src' and not name.startswith('src.'):continue
        paths=list(getattr(module,'__path__',()))
        if getattr(module,'__file__',None):paths.append(module.__file__)
        if not paths or any(not Path(path).resolve().is_relative_to(code) for path in paths):
            raise RuntimeError('Restart the kernel before changing the CoProjNet checkout.')
    sys.path[:]=[str(code),*[path for path in sys.path if path!=str(code)]]
    data=Path(os.environ.get('COPROJNET_TUTORIAL_DATA',root/'data')).resolve()
    out=Path(os.environ.get('COPROJNET_TUTORIAL_OUTPUT',root/'outputs')).resolve()
    out.mkdir(parents=True,exist_ok=True)
    if require_common and not (data/'common/metadata.parquet').is_file():
        raise FileNotFoundError('Extract the common input pack under the data folder; see Data.md.')
    return root,data,out


def file_sha256(path):
    """Hash files in bounded chunks rather than materializing their bytes."""
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(2**20),b''):h.update(chunk)
    return h.hexdigest()


def standardization_statistics(values):
    """Float64 training statistics, with unit scale for constant columns."""
    import numpy as np
    values=np.asarray(values)
    mean=values.mean(0,dtype=np.float64)
    std=values.std(0,dtype=np.float64)
    std[std==0]=1
    return mean,std


def standardize_pair(x,z,xm,xs,zm,zs):
    """Preserve archived float32→float64 standardization→float32 cast order."""
    import numpy as np
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        a=((np.asarray(x,dtype=np.float32).astype(np.float64)-xm)/xs).astype(np.float32)
        b=((np.asarray(z,dtype=np.float32).astype(np.float64)-zm)/zs).astype(np.float32)
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite model inputs')
    return np.ascontiguousarray(a),np.ascontiguousarray(b)


def percent_label(count,total,places=1):
    """Round exact count ratios with the figure's half-up convention."""
    value=Decimal(int(count))*Decimal(100)/Decimal(int(total))
    rounded=value.quantize(Decimal(1).scaleb(-places),rounding=ROUND_HALF_UP)
    return f'{rounded:.{places}f}%'

digest = file_sha256
sha256 = file_sha256


def verify_inputs(directory):
    """Verify the prepared original panel data, without depending on author paths."""
    directory = Path(directory)
    manifest = directory / "input_manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Missing manuscript figure data: {manifest}. Extract 08_manuscript_figure_data.zip; see Data.md."
        )
    records = json.loads(manifest.read_text(encoding="utf-8"))
    if isinstance(records, dict):
        records = records.get("files", records.get("inputs", []))
    for record in records:
        filename = record.get("file", record.get("path"))
        if filename is None:
            raise ValueError("An input record has no file key")
        p = directory / filename
        if not p.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Unsafe figure data path")
        if file_sha256(p) != record["sha256"]:
            raise ValueError(f"Manuscript figure input checksum mismatch: {filename}")
    return records


def _visible_text(fig):
    import matplotlib

    hidden = set()
    for ax in fig.axes:
        for axis, limits in [(ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())]:
            lo, hi = sorted(limits)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo <= tick.get_loc() <= hi:
                    hidden.update([id(tick.label1), id(tick.label2)])
    return [
        t
        for t in fig.findobj(matplotlib.text.Text)
        if t.get_visible() and t.get_text().strip() and id(t) not in hidden
    ]


def export(fig, output_dir, name, groups=None):
    """Keep the declared physical frame; record measured geometry, render and preview."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from IPython.display import Image, display
    from PIL import Image as PILImage
    from .manuscript_figures._alignment import require_matplotlib_panel_alignment

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    options = {}
    if isinstance(groups, dict):
        options.update(groups)
    elif groups is not None:
        ids = {ax: f"axes{i}" for i, ax in enumerate(fig.axes)}
        options["panel_ids"] = ids
        options["row_groups"] = [[ids.get(ax, ax) for ax in row] for row in groups]
    alignment = require_matplotlib_panel_alignment(
        fig,
        json_out=out / f"{name}.alignment.json",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        **options,
    )
    width, height = fig.canvas.get_width_height()
    renderer = fig.canvas.get_renderer()
    outside = []
    for t in _visible_text(fig):
        box = t.get_window_extent(renderer)
        if t.get_clip_on():
            continue
        if box.x0 < -1 or box.y0 < -1 or box.x1 > width + 1 or box.y1 > height + 1:
            outside.append(t.get_text())
    if outside:
        raise ValueError(f"{name}: text outside fixed canvas: {outside}")
    files = {}
    with matplotlib.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": None}):
        for suffix in ("png", "pdf", "svg"):
            path = out / f"{name}.{suffix}"
            fig.savefig(path, dpi=600, bbox_inches=None, facecolor=fig.get_facecolor())
            files[suffix] = dict(bytes=path.stat().st_size, sha256=file_sha256(path))
    glyphs = [t.get_fontsize() for t in _visible_text(fig)]
    report = dict(
        width_mm=float(fig.get_figwidth() * 25.4),
        height_mm=float(fig.get_figheight() * 25.4),
        png_dpi=600,
        fixed_canvas=True,
        text_outside_canvas=outside,
        editable_text=True,
        minimum_matplotlib_font_pt=min(glyphs) if glyphs else None,
        three_dimensional_content="Rasterized original renderer where present; labels and statistical marks retain vectors",
        alignment_verdict=alignment.get("verdict"),
        files=files,
    )
    (out / f"{name}.qa.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with PILImage.open(out / f"{name}.png") as im:
        im.thumbnail((1250, 1100))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
    display(Image(data=buf.getvalue()))
    plt.close(fig)
    return out / f"{name}.png"
